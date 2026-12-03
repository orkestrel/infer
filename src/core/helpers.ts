import type { AnyFunction, JSONValue, RandomFunction } from '@orkestrel/contract'
import type {
	JudgeAnswer,
	JudgeQuestion,
	JudgeRequest,
	Message,
	ProviderRequest,
	ProviderResult,
	ProviderStreamOptions,
} from '@orkestrel/agent'
import {
	collectQuestionKeys,
	copyJSON,
	describeQuestionRefusal,
	isJudgeEntry,
	isJudgeQuestion,
	JudgeError,
	judgeQuestionContract,
	THINK_CLOSE,
	THINK_OPEN,
} from '@orkestrel/agent'
import { decodeBase64, decodeUTF8, encodeBase64, encodeHex } from '@orkestrel/codec'
import type { PDFSourceInput } from '@orkestrel/pdf'
import {
	createPDFDocument,
	createPDFPageRenderer,
	isPDFSource,
	PDF_GRID_PRESET_TOKENS,
} from '@orkestrel/pdf'
import type {
	AdapterInterface,
	AdapterOptions,
	AdapterPair,
	AdapterTarget,
	AddCommand,
	Architecture,
	ArchitectureFamily,
	AttendCommand,
	BackboneOptions,
	BatchPage,
	BlockCache,
	BlockLayout,
	BlockMixer,
	CacheFormat,
	CheckFault,
	CheckpointTensor,
	CompactDither,
	CompactTensor,
	CompletionResult,
	ConvolveCommand,
	DecayCommand,
	DeltaBlock,
	DeltaSnapshot,
	DraftProposal,
	TokenDistribution,
	DeltaState,
	Digest,
	DrafterLayout,
	DrafterResult,
	ExecutorContext,
	ImageEmbedding,
	ImageGrid,
	ImageTensor,
	NormalizeCommand,
	PDFEncodePagesOptions,
	PDFRenderImagesOptions,
	PNGFile,
	PNGHeader,
	Projector,
	Raster,
	ResampleKernel,
	JPEGBits,
	JPEGComponent,
	JPEGFrame,
	JPEGHuffman,
	JPEGScan,
	JPEGTables,
	RotaryPosition,
	RotateCommand,
	RoundLayout,
	SequenceEntry,
	SharedPoolLayout,
	EncoderInterface,
	EncoderOptions,
	ProjectorLayout,
	UnitCommand,
	VisionAttendCommand,
	VisionBlockLayout,
	VisionContext,
	VisionLayout,
	ByteSourceInterface,
	GateCommand,
	GenerationOptions,
	GenerationReason,
	GGUFBigIntEncoding,
	GGUFEncoding,
	GGUFFormat,
	GGUFHeader,
	GGUFNumberEncoding,
	GGUFTensor,
	GGUFValue,
	HeadRecord,
	HeadWeights,
	InferErrorContext,
	InferProviderOptions,
	MemoryLayout,
	MultiplyCommand,
	OptimizerStep,
	DeviceChoiceInput,
	DeviceChoiceResult,
	DeviceLimits,
	DeviceRefusal,
	DeviceTier,
	PassAdapterLayout,
	PassAdapterPair,
	PassBinding,
	PassDispatch,
	PassPlan,
	PassPlanInput,
	PassSectionEntry,
	PassSectionLayout,
	RecurCommand,
	SafetensorsTensor,
	SamplerOptions,
	SectionEntry,
	SectionFormat,
	SectionInterface,
	SectionOptions,
	SectionTarget,
	ShaderFeatures,
	SHA256State,
	ThreadMessage,
	ThreadSetup,
	TokenSpan,
	TokenizerInterface,
	TrainPlan,
	MatrixLayout,
	NormLayout,
	VisionPassDispatch,
	VisionPassPlan,
	VisionPassPlanInput,
	WeightFormat,
	WeightLayout,
	GoObject,
	GoValue,
	ToolScan,
} from './types.js'
import type { THREAD_OPCODES } from './constants.js'
import {
	admitValue,
	attempt,
	canonicalStringify,
	describeFaults,
	isArray,
	isBoolean,
	isFiniteNumber,
	isFunction,
	isJSONValue,
	isMap,
	isNonEmptyString,
	isNonNegativeInteger,
	isNull,
	isNumber,
	isRecord,
	isSafeInteger,
	isSharedArrayBuffer,
	isString,
	isUint32Array,
	isUndefined,
	keyOf,
	literalOf,
	parseJSON,
	seededRandom,
	truncateFaultText,
} from '@orkestrel/contract'
import type { TimeoutInterface } from '@orkestrel/timeout'
import { isTimeoutDuration, MAX_TIMEOUT_MS } from '@orkestrel/timeout'
import type { TemplateRuntimeValue } from '@orkestrel/template'
import { normalizeTemplateValue } from '@orkestrel/template'
import {
	ADAPTER_FORMATS,
	ADAPTER_KEYS,
	ADAPTER_TARGETS,
	ADAPTER_TARGET_SPECS,
	ADAPTER_TENSOR_PATTERN,
	ARCHITECTURE_FAMILIES,
	ARCHITECTURE_KEYS,
	BLOCK_TENSORS,
	CLIP_ARCHITECTURE,
	CLIP_KEYS,
	CLIP_PROJECTOR,
	GELU_COEFFICIENT,
	GELU_LIMIT,
	GELU_SCALE,
	PROJECTOR_KEYS,
	VISION_PRE_NORM,
	VISION_THETA,
	CONVOLUTION_TAPS,
	DELTA_SNAPSHOT_MAX,
	DEVICE_REFUSALS,
	DITHER_SNAP,
	GGUF_ALIGNMENT,
	GGUF_BIGINT_BOUNDS,
	GGML_TYPES,
	GGUF_BLOCKS,
	GGUF_DIMENSION_LIMIT,
	GGUF_ENCODING_BYTES,
	GGUF_ENCODINGS,
	GGUF_FORMATS,
	GGUF_HEADER_LIMIT,
	GGUF_INTEGER_BOUNDS,
	GGUF_KEYS,
	GGUF_CHUNK,
	GGUF_MAGIC,
	GGUF_VERSION,
	GGUF_VERSIONS,
	HEAD_RECORD_PREFIX,
	HEAD_TENSORS,
	LLAMA_BLOCK_TENSORS,
	LLAMA_BOOKKEEPING,
	LLAMA_CONTEXT,
	LLAMA_TENSORS,
	LLAMA_THETA,
	ROTARY_SECTIONS,
	ROUND_ROWS,
	DRAFTER_TENSORS,
	IMAGE_TOKEN_CEILING,
	IMAGE_TOKEN_FLOOR,
	PNG_ADAM7,
	PNG_CHANNELS,
	PNG_CODE_ORDER,
	PNG_DEPTH_SCALES,
	PNG_DIMENSION_LIMIT,
	PNG_DISTANCE_CODES,
	PNG_LENGTH_CODES,
	PNG_SAMPLE_LIMIT,
	PNG_SIGNATURE,
	RESAMPLE_LIMIT,
	RESAMPLE_PRECISION,
	JPEG_ARITHMETIC,
	JPEG_FAST_BITS,
	JPEG_IDCT,
	JPEG_LOSSLESS,
	JPEG_MARKERS,
	JPEG_TAGS,
	JPEG_YCBCR,
	JPEG_ZIGZAG,
	MEMORY_PAGE,
	SAFETENSORS_FORMATS,
	SAFETENSORS_HEADER_LIMIT,
	SAFETENSORS_INDEX,
	TOKEN_TYPES,
	END_TOKEN_NAMES,
	UTF8_ENCODER,
	ATTEND_LOCALS,
	ATTEND_TILE,
	TILE_LOCALS,
	CONVOLVE_LOCALS,
	EXPONENTIAL_LARGEST,
	EXPONENTIAL_LN2_HIGH,
	EXPONENTIAL_LN2_LOW,
	EXPONENTIAL_LOCALS,
	EXPONENTIAL_LOG2E,
	EXPONENTIAL_OVERFLOW,
	EXPONENTIAL_POWERS,
	EXPONENTIAL_RESCUE,
	EXPONENTIAL_SMALLEST,
	EXPONENTIAL_SUBNORMAL,
	EXPONENTIAL_TAYLOR,
	EXPONENTIAL_UNDERFLOW,
	GATE_LOCALS,
	RECUR_LOCALS,
	KERNEL_BAND,
	KERNEL_GROUP,
	KERNEL_PAGES,
	KERNEL_TILE,
	INFER_PROVIDER_SAMPLER,
	LITTLE_ENDIAN,
	MEMORY_ALIGNMENT,
	MULTIPLY_LOCALS,
	MULTIPLY_PARTS,
	MULTIPLY_SOURCES,
	EMBED_SOURCES,
	PASS_DECODE,
	PASS_FRAGMENTS,
	PASS_GEMM_MIN,
	PASS_GEMM_TILE,
	PASS_TILE,
	PASS_SELECT_LIMIT,
	PASS_SOURCES,
	PASS_WORKGROUP,
	TRANSPOSE_SOURCES,
	VISION_PASS_SOURCES,
	SAMPLER_SELECTION_LIMIT,
	SECTION_FORMATS,
	SECTION_KEYS,
	SECTION_TARGETS,
	SECTION_TARGET_SUFFIXES,
	SECTION_TENSOR_PATTERN,
	SEED_LIMIT,
	SHA256_PATTERN,
	SHA256_ROUNDS,
	SHA256_START,
	SHA256_BLOCKS,
	SHA256_LIMIT,
	SHA256_PIECE,
	PIECE_LIMIT,
	THREAD_FAULT_LIMIT,
	THREAD_STATUS_SLOTS,
	THREAD_TIMEOUT,
	WASM_OPCODES,
	WASM_SIMD,
	WASM_TYPES,
	ACTIVATION_FORMATS,
	PRESENCE_WINDOW,
	QWEN35_ELEMENT_PATTERN,
	QWEN35_RESPONSE_CLOSE,
	QWEN35_RESPONSE_OPEN,
	QWEN35_TAG_PATTERN,
	QWEN35_TOOL_CLOSE,
	QWEN35_TOOL_OPEN,
	QWEN35_TOOL_POSTAMBLE,
	QWEN35_TOOL_PREAMBLE,
	QWEN35_TURN_CLOSE,
	QWEN35_TURN_OPEN,
	TOOL_ID_ALPHABET,
	TOOL_ID_LENGTH,
	TOOL_ID_PREFIX,
} from './constants.js'
import { headRecordContract } from './contracts.js'
import { isInferError, InferError } from './errors.js'
import { parseGoFloat, parseGoInteger } from './parsers.js'
import {
	isAbsent,
	isAdapterPair,
	isAdapterTarget,
	isCompactDither,
	isDrafter,
	isEncoder,
	isIntegerList,
	isLogitBias,
	isMinP,
	isPDFEncodePagesOptions,
	isPDFRenderImagesOptions,
	isPositiveInteger,
	isPositiveNumber,
	isSectionEntry,
	isSectionFormat,
	isSectionTarget,
	isSeed,
	isShiftOptions,
	isStop,
	isTemperature,
	isThinkingReplay,
	isThreadProgram,
	isTopP,
} from './validators.js'

/**
 * Renders untrusted text for a diagnostic: JSON-encoded and capped at 64 UTF-16 code units, so
 * malformed input cannot fake or balloon the message.
 *
 * @param text - The untrusted text
 * @returns The quoted, capped text
 *
 * @example
 * ```ts
 * quoteFaultText('blk.0') // '"blk.0"'
 * ```
 */
export function quoteFaultText(text: string): string {
	return JSON.stringify(truncateFaultText(text, 64))
}

/**
 * Renders a value a refusal expects to be a number: a number as `String` writes it, and any other
 * value as `of type` followed by its `typeof` name.
 *
 * @param value - The refused value
 * @returns The rendered value
 *
 * @example
 * ```ts
 * renderNumber(0) // '0'
 * renderNumber('7') // 'of type string'
 * ```
 */
export function renderNumber(value: unknown): string {
	return isNumber(value) ? String(value) : `of type ${typeof value}`
}

/**
 * Refuses with the `ARGUMENT` code when a row of a fault table fails, naming every failing row in
 * one refusal.
 *
 * @remarks
 * It joins the `fault` texts of the failing rows, in table order, with `; `, and passes them to
 * `render`, which returns the whole message. The error's `context` holds every member of each
 * failing row's `detail`, in table order. A table whose rows all pass returns.
 *
 * @param faults - The fault table
 * @param render - Builds the refusal's message from the joined fault texts
 *
 * @example
 * ```ts
 * checkFaults([[{ limit: 0 }, false, 'its limit is 0']], (named) => `A run refuses: ${named}.`) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkFaults(
	faults: readonly CheckFault[],
	render: (named: string) => string,
): void {
	const found = faults.filter(([, valid]) => !valid)
	if (found.length === 0) return
	throw new InferError(render(found.map(([, , fault]) => fault).join('; ')), {
		code: 'ARGUMENT',
		context: Object.fromEntries(found.flatMap(([detail]) => Object.entries(detail))),
	})
}

/**
 * Builds the fault-table row of a token cap, which passes when it is absent or a positive integer.
 *
 * @param limit - The cap's value, or undefined when absent
 * @returns The row, whose `detail` holds `limit`
 *
 * @example
 * ```ts
 * buildLimitFault(0) // [{ limit: 0 }, false, 'its limit is 0, not a positive integer']
 * ```
 */
export function buildLimitFault(limit: unknown): CheckFault {
	return [
		{ limit },
		limit === undefined || isPositiveInteger(limit),
		`its limit is ${renderNumber(limit)}, not a positive integer`,
	]
}

/**
 * Builds the infer error a byte source raises for a host failure.
 *
 * @remarks
 * When the signal has aborted by the time the failure is wrapped, it builds an `ABORT` error carrying
 * the signal's reason, whatever the failure, because a host rejects an aborted request with its own
 * error or with the reason itself, which may be an infer error. Otherwise it returns an infer error
 * unchanged, and every other failure becomes a `SOURCE` error carrying it as the cause.
 *
 * @param cause - The caught failure
 * @param message - The refusal to report for a `SOURCE` error
 * @param signal - The signal the failed operation ran under, if any
 * @returns The error to throw
 *
 * @example
 * ```ts
 * buildSourceError(new Error('ENOENT'), 'The file cannot be read.').code // 'SOURCE'
 * ```
 */
export function buildSourceError(
	cause: unknown,
	message: string,
	signal?: AbortSignal,
): InferError {
	if (signal?.aborted === true) {
		return new InferError('The read was aborted by its signal.', {
			code: 'ABORT',
			cause: signal.reason,
		})
	}
	if (isInferError(cause)) return cause
	return new InferError(message, { code: 'SOURCE', cause })
}

/**
 * Checks a byte range against the size of the file it reads.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when `offset` or `length` is not a non-negative safe integer, and
 * with the `SOURCE` code when the range ends past `size`.
 *
 * @param offset - The first byte of the range
 * @param length - The number of bytes in the range
 * @param size - The file's length in bytes
 *
 * @example
 * ```ts
 * checkRead(0, 4, 2) // throws InferError { code: 'SOURCE' }
 * ```
 */
export function checkRead(offset: number, length: number, size: number): void {
	if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(length) || length < 0) {
		throw new InferError(
			`A read takes a non-negative integer offset and length; it received offset ${String(offset)} and length ${String(length)}.`,
			{ code: 'ARGUMENT', context: { offset, length } },
		)
	}
	if (offset + length > size) {
		throw new InferError(
			`The read of bytes ${offset} to ${offset + length} ends past the ${size}-byte file.`,
			{ code: 'SOURCE', context: { offset, length, size } },
		)
	}
}

/**
 * Refuses a byte source's size that is not a non-negative integer, with the `ARGUMENT` code.
 *
 * @remarks
 * The message names the source that takes the size, and the error's `context` holds `size`.
 *
 * @param size - The file's length in bytes
 * @param subject - The source that takes the size, such as `A file source`
 *
 * @example
 * ```ts
 * checkSourceSize(-1, 'A file source') // throws InferError { code: 'ARGUMENT', context: { size: -1 } }
 * ```
 */
export function checkSourceSize(size: number, subject: string): void {
	if (matchesCount(size, 0)) return
	throw new InferError(
		`${subject} takes a non-negative integer size; it received ${String(size)}.`,
		{ code: 'ARGUMENT', context: { size } },
	)
}

/**
 * Refuses a byte source's piece that is not an integer from 1 to `PIECE_LIMIT`, with the
 * `ARGUMENT` code.
 *
 * @remarks
 * The message names the source that takes the piece, and the error's `context` holds `piece`.
 *
 * @param piece - The most bytes one host read takes
 * @param subject - The source that takes the piece, such as `A file source`
 *
 * @example
 * ```ts
 * checkSourcePiece(0, 'A file source') // throws InferError { code: 'ARGUMENT', context: { piece: 0 } }
 * ```
 */
export function checkSourcePiece(piece: number, subject: string): void {
	if (matchesCount(piece, 1) && piece <= PIECE_LIMIT) return
	throw new InferError(
		`${subject} takes a piece from 1 to ${PIECE_LIMIT} bytes; it received ${String(piece)}.`,
		{ code: 'ARGUMENT', context: { piece } },
	)
}

/**
 * Splits a byte range into consecutive pieces of at most `piece` bytes, in order.
 *
 * @param offset - The range's first byte
 * @param length - The range's length in bytes, a non-negative integer
 * @param piece - The most bytes one piece holds, a positive integer
 * @returns Each piece's first byte and length; none for an empty range
 *
 * @example
 * ```ts
 * computePieces(10, 5, 2) // [[10, 2], [12, 2], [14, 1]]
 * ```
 */
export function computePieces(
	offset: number,
	length: number,
	piece: number,
): ReadonlyArray<readonly [offset: number, length: number]> {
	return Array.from(
		{ length: Math.ceil(length / piece) },
		(_, index) => [offset + index * piece, Math.min(piece, length - index * piece)] as const,
	)
}

/**
 * Builds the headers of one byte-range request: the caller's headers, without any `range` header of
 * theirs, plus the range.
 *
 * @param headers - The caller's headers, if any
 * @param first - The first byte to request
 * @param last - The last byte to request, inclusive
 * @returns The request headers
 *
 * @example
 * ```ts
 * buildRangeHeaders({ authorization: 'Bearer t', Range: 'x' }, 0, 3) // { authorization: 'Bearer t', range: 'bytes=0-3' }
 * ```
 */
export function buildRangeHeaders(
	headers: Readonly<Record<string, string>> | undefined,
	first: number,
	last: number,
): Readonly<Record<string, string>> {
	return {
		...Object.fromEntries(
			Object.entries(headers ?? {}).filter(([name]) => name.toLowerCase() !== 'range'),
		),
		range: `bytes=${first}-${last}`,
	}
}

/**
 * Renders the status and the `Content-Range` header a byte-range response answered with, for a
 * refusal.
 *
 * @param response - The response
 * @returns The status and the header quoted through `quoteFaultText`, as `"null"` when the response
 * carries none
 *
 * @example
 * ```ts
 * renderRangeResponse(new Response(null, { status: 200 })) // 'status 200 and Content-Range "null"'
 * ```
 */
export function renderRangeResponse(response: Response): string {
	return `status ${response.status} and Content-Range ${quoteFaultText(String(response.headers.get('content-range')))}`
}

/**
 * Sends one byte-range request and returns the response, mapping a failure to an infer error.
 *
 * @remarks
 * Rejects with the `ABORT` code when the signal aborts, and with the `SOURCE` code, carrying the
 * host's failure, when the request cannot be sent. The function is called with no receiver, so the
 * global `fetch` may be passed as is.
 *
 * @param fetcher - The function to send the request through
 * @param url - The file's URL
 * @param headers - The request headers, the range among them
 * @param signal - Cancels the request
 * @returns The response, whatever its status
 *
 * @example
 * ```ts
 * const response = await requestRange(fetch, url, buildRangeHeaders(undefined, 0, 0))
 * response.status // 206
 * ```
 */
export async function requestRange(
	fetcher: typeof fetch,
	url: string,
	headers: Readonly<Record<string, string>>,
	signal?: AbortSignal,
): Promise<Response> {
	try {
		return await fetcher(url, signal === undefined ? { headers } : { headers, signal })
	} catch (error) {
		throw buildSourceError(error, `The request for ${quoteFaultText(url)} failed.`, signal)
	}
}

/**
 * Reads a response's whole body, mapping a failure to an infer error.
 *
 * @remarks
 * Rejects with the `ABORT` code when the signal aborts, and with the `SOURCE` code, carrying the
 * host's failure, when the body cannot be read.
 *
 * @param response - The response
 * @param signal - The signal the request ran under, if any
 * @returns The body's bytes
 *
 * @example
 * ```ts
 * const bytes = await readResponseBytes(response)
 * ```
 */
export async function readResponseBytes(
	response: Response,
	signal?: AbortSignal,
): Promise<Uint8Array<ArrayBuffer>> {
	try {
		return new Uint8Array(await response.arrayBuffer())
	} catch (error) {
		throw buildSourceError(
			error,
			`The body of ${quoteFaultText(response.url)} could not be read.`,
			signal,
		)
	}
}

/**
 * Returns the smallest multiple of an alignment at or above an offset.
 *
 * @param offset - The offset to align
 * @param alignment - The positive alignment
 * @returns The aligned offset
 *
 * @example
 * ```ts
 * alignOffset(33, 32) // 64
 * ```
 */
export function alignOffset(offset: number, alignment: number): number {
	return Math.ceil(offset / alignment) * alignment
}

/**
 * Computes the number of elements a tensor of the given extents holds.
 *
 * @param dimensions - The extent of each dimension
 * @returns The product of the extents
 *
 * @example
 * ```ts
 * computeElements([576, 49152]) // 28311552
 * ```
 */
export function computeElements(dimensions: readonly number[]): number {
	return dimensions.reduce((product, extent) => product * extent, 1)
}

/**
 * Computes the number of bytes a tensor's data occupies.
 *
 * @remarks
 * A row of the innermost extent takes `extent / elements` blocks of `GGUF_BLOCKS[format]`, and the
 * remaining extents count rows. An innermost extent that is no multiple of the format's block gives
 * a fraction of a block, which `matchesBlocks` reports.
 *
 * @param tensor - The tensor record
 * @returns The block count times the format's block bytes
 *
 * @example
 * ```ts
 * computeTensorBytes({ name: 'output_norm.weight', dimensions: [576], format: 'BF16', offset: 0 }) // 1152
 * computeTensorBytes({ name: 'blk.0.ffn_down.weight', dimensions: [1536, 576], format: 'Q6_K', offset: 0 }) // 725760
 * ```
 */
export function computeTensorBytes(tensor: GGUFTensor): number {
	const { elements, bytes } = GGUF_BLOCKS[tensor.format]
	return (computeElements(tensor.dimensions) / elements) * bytes
}

/**
 * Checks whether a tensor's innermost extent holds a whole number of its format's blocks.
 *
 * @remarks
 * A block never spans two rows, so each row of a quantized tensor must end on a block's boundary.
 * Every extent of a format with one element a block qualifies.
 *
 * @param dimensions - The extent of each dimension, innermost first
 * @param format - The tensor's format
 * @returns True if the innermost extent is a multiple of the format's block elements; false otherwise
 *
 * @example
 * ```ts
 * matchesBlocks([256, 4], 'Q4_K') // true
 * matchesBlocks([16, 2], 'Q8_0') // false, though the 32 elements fill one block
 * ```
 */
export function matchesBlocks(dimensions: readonly number[], format: GGUFFormat): boolean {
	return (dimensions[0] ?? 1) % GGUF_BLOCKS[format].elements === 0
}

/**
 * Finds the ggml tensor type a GGUF file stores under a numeric identifier.
 *
 * @param code - The identifier the file stores
 * @returns The type's `GGML_TYPES` name, or undefined when the identifier names no ggml type
 *
 * @example
 * ```ts
 * findGGMLType(2) // 'Q4_0'
 * findGGMLType(4) // undefined, ggml retired it
 * ```
 */
export function findGGMLType(code: number): string | undefined {
	return Object.entries(GGML_TYPES).find(([, id]) => id === code)?.[0]
}

/**
 * Finds the GGUF metadata encoding a file stores under a numeric identifier.
 *
 * @param code - The identifier the file stores
 * @returns The encoding, or undefined when the identifier names none
 *
 * @example
 * ```ts
 * findGGUFEncoding(8) // 'string'
 * findGGUFEncoding(13) // undefined
 * ```
 */
export function findGGUFEncoding(code: number): GGUFEncoding | undefined {
	const name = Object.entries(GGUF_ENCODINGS).find(([, id]) => id === code)?.[0]
	return keyOf(GGUF_ENCODINGS)(name) ? name : undefined
}

/**
 * Finds the tensor format a file stores under a numeric `ggml_type` identifier.
 *
 * @param code - The identifier the file stores
 * @returns The format, or undefined when the runtime reads no format of that identifier
 *
 * @example
 * ```ts
 * findGGUFFormat(30) // 'BF16'
 * findGGUFFormat(8) // 'Q8_0'
 * findGGUFFormat(2) // undefined, Q4_0 is not read
 * ```
 */
export function findGGUFFormat(code: number): GGUFFormat | undefined {
	const name = Object.entries(GGUF_FORMATS).find(([, id]) => id === code)?.[0]
	return keyOf(GGUF_FORMATS)(name) ? name : undefined
}

/**
 * Checks that a header buffer holds a span of bytes.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the span ends past the buffer. The error's context carries the
 * span's `end`, so a reader holding only a prefix of the file can read a longer prefix and retry.
 *
 * @param view - The header bytes read so far
 * @param offset - The first byte of the span
 * @param length - The number of bytes in the span
 *
 * @example
 * ```ts
 * checkBytes(new DataView(new ArrayBuffer(4)), 0, 8) // throws InferError { code: 'FORMAT' }
 * ```
 */
export function checkBytes(view: DataView, offset: number, length: number): void {
	if (offset + length <= view.byteLength) return
	throw new InferError(
		`The GGUF header is truncated: it needs bytes ${offset} to ${offset + length}, past the ${view.byteLength} bytes it holds.`,
		{ code: 'FORMAT', context: { offset, end: offset + length, available: view.byteLength } },
	)
}

/**
 * Extracts the byte a truncated-header refusal needs the header to reach.
 *
 * @param error - The caught value
 * @returns The end offset `checkBytes` recorded, or undefined for any other value
 *
 * @example
 * ```ts
 * extractTruncation(new InferError('Truncated.', { code: 'FORMAT', context: { end: 40 } })) // 40
 * ```
 */
export function extractTruncation(error: unknown): number | undefined {
	if (!isInferError(error) || error.code !== 'FORMAT') return undefined
	const end = error.context?.['end']
	return isNumber(end) ? end : undefined
}

/**
 * Reads a GGUF 64-bit count or length and refuses one larger than the bytes left could hold.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the count exceeds `limit`, which the caller derives from the
 * bytes the file has left and the smallest size one counted item can take, so a hostile count
 * refuses before anything is allocated for it.
 *
 * @param view - The header bytes
 * @param offset - The byte the count starts at
 * @param limit - The largest count the file has room for
 * @returns The count
 *
 * @example
 * ```ts
 * readGGUFCount(view, 8, 100) // the tensor count, at most 100
 * ```
 */
export function readGGUFCount(view: DataView, offset: number, limit: number): number {
	checkBytes(view, offset, 8)
	const count = view.getBigUint64(offset, true)
	if (count > BigInt(Math.max(0, Math.floor(limit)))) {
		throw new InferError(
			`The GGUF header declares a count of ${count} at byte ${offset}; the file has room for at most ${Math.max(0, Math.floor(limit))}.`,
			{ code: 'FORMAT', context: { offset, count: String(count), limit } },
		)
	}
	return Number(count)
}

/**
 * Reads one GGUF string: a 64-bit byte length, then that many bytes of UTF-8.
 *
 * @param view - The header bytes
 * @param offset - The byte the string starts at
 * @param size - The file's length in bytes
 * @returns The text and the byte after it
 *
 * @example
 * ```ts
 * readGGUFString(view, 24, size) // ['general.architecture', 52]
 * ```
 */
export function readGGUFString(
	view: DataView,
	offset: number,
	size: number,
): readonly [text: string, end: number] {
	const length = readGGUFCount(view, offset, size - offset - 8)
	checkBytes(view, offset + 8, length)
	const text = decodeUTF8(new Uint8Array(view.buffer, view.byteOffset + offset + 8, length))
	if (text === undefined) {
		throw new InferError(`The GGUF string at byte ${offset} is not well-formed UTF-8.`, {
			code: 'FORMAT',
			context: { offset, length },
		})
	}
	return [text, offset + 8 + length]
}

/**
 * Reads a run of GGUF strings laid end to end.
 *
 * @param view - The header bytes
 * @param offset - The byte the first string starts at
 * @param count - The number of strings
 * @param size - The file's length in bytes
 * @returns The strings, in order, and the byte after the last
 *
 * @example
 * ```ts
 * readGGUFStrings(view, offset, 49152, size)[0].length // 49152
 * ```
 */
export function readGGUFStrings(
	view: DataView,
	offset: number,
	count: number,
	size: number,
): readonly [texts: readonly string[], end: number] {
	const texts: string[] = []
	let position = offset
	for (let index = 0; index < count; index += 1) {
		const [text, end] = readGGUFString(view, position, size)
		texts.push(text)
		position = end
	}
	return [texts, position]
}

/**
 * Reads one GGUF number of a fixed-width encoding a JavaScript number holds exactly.
 *
 * @param view - The bytes
 * @param offset - The byte the number starts at
 * @param encoding - The number's encoding
 * @returns The number
 *
 * @example
 * ```ts
 * readGGUFNumber(view, 4, 'uint32') // 3, a version
 * ```
 */
export function readGGUFNumber(
	view: DataView,
	offset: number,
	encoding: GGUFNumberEncoding,
): number {
	switch (encoding) {
		case 'uint8':
			return view.getUint8(offset)
		case 'int8':
			return view.getInt8(offset)
		case 'uint16':
			return view.getUint16(offset, true)
		case 'int16':
			return view.getInt16(offset, true)
		case 'uint32':
			return view.getUint32(offset, true)
		case 'int32':
			return view.getInt32(offset, true)
		case 'float32':
			return view.getFloat32(offset, true)
		case 'float64':
			return view.getFloat64(offset, true)
	}
}

/**
 * Reads one GGUF boolean byte, refusing every byte but 0 and 1.
 *
 * @param view - The header bytes
 * @param offset - The byte to read
 * @returns The boolean
 *
 * @example
 * ```ts
 * readGGUFBoolean(new DataView(Uint8Array.of(1).buffer), 0) // true
 * ```
 */
export function readGGUFBoolean(view: DataView, offset: number): boolean {
	checkBytes(view, offset, 1)
	const byte = view.getUint8(offset)
	if (byte > 1) {
		throw new InferError(`The GGUF boolean at byte ${offset} holds ${byte}, neither 0 nor 1.`, {
			code: 'FORMAT',
			context: { offset, byte },
		})
	}
	return byte === 1
}

/**
 * Reads one GGUF metadata value of a stored encoding identifier.
 *
 * @remarks
 * Thrown with the `FORMAT` code for an identifier no encoding names, an array of arrays, a boolean
 * byte other than 0 or 1, or a value that runs past the file.
 *
 * @param view - The header bytes
 * @param offset - The byte the value starts at, after its encoding identifier
 * @param code - The encoding identifier the file stores
 * @param size - The file's length in bytes
 * @returns The value and the byte after it
 *
 * @example
 * ```ts
 * readGGUFValue(view, offset, GGUF_ENCODINGS.uint32, size) // [{ encoding: 'uint32', value: 30 }, offset + 4]
 * ```
 */
export function readGGUFValue(
	view: DataView,
	offset: number,
	code: number,
	size: number,
): readonly [value: GGUFValue, end: number] {
	const encoding = findGGUFEncoding(code)
	if (encoding === undefined) {
		throw new InferError(
			`The GGUF value at byte ${offset} names encoding ${code}, which no GGUF encoding defines.`,
			{ code: 'FORMAT', context: { offset, encoding: code } },
		)
	}
	switch (encoding) {
		case 'string': {
			const [value, end] = readGGUFString(view, offset, size)
			return [{ encoding, value }, end]
		}
		case 'array':
			return readGGUFArray(view, offset, size)
		case 'bool':
			return [{ encoding, value: readGGUFBoolean(view, offset) }, offset + 1]
		case 'uint64':
			checkBytes(view, offset, 8)
			return [{ encoding, value: view.getBigUint64(offset, true) }, offset + 8]
		case 'int64':
			checkBytes(view, offset, 8)
			return [{ encoding, value: view.getBigInt64(offset, true) }, offset + 8]
		default:
			checkBytes(view, offset, GGUF_ENCODING_BYTES[encoding])
			return [
				{ encoding, value: readGGUFNumber(view, offset, encoding) },
				offset + GGUF_ENCODING_BYTES[encoding],
			]
	}
}

/**
 * Reads one GGUF array value: its element encoding, its 64-bit count, then its elements.
 *
 * @remarks
 * Thrown with the `FORMAT` code for an array of arrays, an unknown element encoding, or a count the
 * file has no room for.
 *
 * @param view - The header bytes
 * @param offset - The byte the array starts at, after its encoding identifier
 * @param size - The file's length in bytes
 * @returns The array value and the byte after it
 *
 * @example
 * ```ts
 * readGGUFArray(view, offset, size)[0] // { encoding: 'array', element: 'string', value: [...] }
 * ```
 */
export function readGGUFArray(
	view: DataView,
	offset: number,
	size: number,
): readonly [value: GGUFValue, end: number] {
	checkBytes(view, offset, 4)
	const code = view.getUint32(offset, true)
	const element = findGGUFEncoding(code)
	if (element === undefined || element === 'array') {
		throw new InferError(
			`The GGUF array at byte ${offset} holds elements of encoding ${code}; an array holds numbers, booleans, or strings.`,
			{ code: 'FORMAT', context: { offset, element: code } },
		)
	}
	const start = offset + 12
	const width = element === 'string' ? 8 : GGUF_ENCODING_BYTES[element]
	const count = readGGUFCount(view, offset + 4, (size - start) / width)
	switch (element) {
		case 'string': {
			const [value, end] = readGGUFStrings(view, start, count, size)
			return [{ encoding: 'array', element, value }, end]
		}
		case 'bool':
			checkBytes(view, start, count)
			return [
				{
					encoding: 'array',
					element,
					value: Array.from({ length: count }, (_, index) => readGGUFBoolean(view, start + index)),
				},
				start + count,
			]
		case 'uint64':
			checkBytes(view, start, count * 8)
			return [
				{
					encoding: 'array',
					element,
					value: Array.from({ length: count }, (_, index) =>
						view.getBigUint64(start + index * 8, true),
					),
				},
				start + count * 8,
			]
		case 'int64':
			checkBytes(view, start, count * 8)
			return [
				{
					encoding: 'array',
					element,
					value: Array.from({ length: count }, (_, index) =>
						view.getBigInt64(start + index * 8, true),
					),
				},
				start + count * 8,
			]
		default:
			checkBytes(view, start, count * width)
			return [
				{
					encoding: 'array',
					element,
					value: Array.from({ length: count }, (_, index) =>
						readGGUFNumber(view, start + index * width, element),
					),
				},
				start + count * width,
			]
	}
}

/**
 * Reads a GGUF header's metadata entries: each a key string, an encoding identifier, and a value.
 *
 * @remarks
 * Thrown with the `FORMAT` code when two entries share a key.
 *
 * @param view - The header bytes
 * @param offset - The byte the first entry starts at
 * @param count - The number of entries
 * @param size - The file's length in bytes
 * @returns The values by key, in file order, and the byte after the last entry
 *
 * @example
 * ```ts
 * readGGUFMetadata(view, 24, 2, size)[0].get('general.architecture') // { encoding: 'string', value: 'llama' }
 * ```
 */
export function readGGUFMetadata(
	view: DataView,
	offset: number,
	count: number,
	size: number,
): readonly [metadata: ReadonlyMap<string, GGUFValue>, end: number] {
	const entries: Array<readonly [string, GGUFValue]> = []
	let position = offset
	for (let index = 0; index < count; index += 1) {
		const [key, after] = readGGUFString(view, position, size)
		checkBytes(view, after, 4)
		const [value, end] = readGGUFValue(view, after + 4, view.getUint32(after, true), size)
		entries.push([key, value])
		position = end
	}
	const repeated = entries.find(
		([key], index) => entries.findIndex(([other]) => other === key) !== index,
	)
	if (repeated !== undefined) {
		throw new InferError(`The GGUF header holds the key ${quoteFaultText(repeated[0])} twice.`, {
			code: 'FORMAT',
			context: { key: repeated[0] },
		})
	}
	return [new Map(entries), position]
}

/**
 * Reads one GGUF tensor record: its name, its dimension count and extents, its format identifier, and
 * its data offset.
 *
 * @remarks
 * Thrown with the `FORMAT` code for a dimension count outside 1 to `GGUF_DIMENSION_LIMIT`, a zero or
 * oversized extent, a format the runtime does not read, an innermost extent that holds a partial
 * block of the tensor's format, or an offset past the file. A refused format is named by its
 * `GGML_TYPES` name and identifier, beside the formats the runtime reads.
 *
 * @param view - The header bytes
 * @param offset - The byte the record starts at
 * @param size - The file's length in bytes
 * @returns The tensor and the byte after its record
 *
 * @example
 * ```ts
 * readGGUFTensorRecord(view, offset, size)[0].format // 'Q4_K'
 * ```
 */
export function readGGUFTensorRecord(
	view: DataView,
	offset: number,
	size: number,
): readonly [tensor: GGUFTensor, end: number] {
	const [name, after] = readGGUFString(view, offset, size)
	checkBytes(view, after, 4)
	const rank = view.getUint32(after, true)
	if (rank < 1 || rank > GGUF_DIMENSION_LIMIT) {
		throw new InferError(
			`The GGUF tensor ${quoteFaultText(name)} declares ${rank} dimensions; a tensor has 1 to ${GGUF_DIMENSION_LIMIT}.`,
			{ code: 'FORMAT', context: { offset, name, rank } },
		)
	}
	const start = after + 4
	checkBytes(view, start, rank * 8 + 12)
	const dimensions = Array.from({ length: rank }, (_, index) => {
		const extent = view.getBigUint64(start + index * 8, true)
		if (extent < 1n || extent > BigInt(size)) {
			throw new InferError(
				`The GGUF tensor ${quoteFaultText(name)} declares an extent of ${extent}; an extent is 1 to the file's ${size} bytes.`,
				{ code: 'FORMAT', context: { offset, name, extent: String(extent) } },
			)
		}
		return Number(extent)
	})
	const code = view.getUint32(start + rank * 8, true)
	const format = findGGUFFormat(code)
	if (format === undefined) {
		const named = findGGMLType(code)
		throw new InferError(
			`The GGUF tensor ${quoteFaultText(name)} has format ${named === undefined ? String(code) : `${named} (${code})`}; the runtime reads ${Object.entries(
				GGUF_FORMATS,
			)
				.map(([key, id]) => `${key} (${id})`)
				.join(', ')}.`,
			{ code: 'FORMAT', context: { offset, name, format: code, ggml: named } },
		)
	}
	if (!matchesBlocks(dimensions, format)) {
		throw new InferError(
			`The GGUF tensor ${quoteFaultText(name)} is ${format} with an innermost extent of ${dimensions[0]}; each row holds whole blocks of ${GGUF_BLOCKS[format].elements} elements.`,
			{ code: 'FORMAT', context: { offset, name, format, extent: dimensions[0] } },
		)
	}
	const position = view.getBigUint64(start + rank * 8 + 4, true)
	if (position > BigInt(size)) {
		throw new InferError(
			`The GGUF tensor ${quoteFaultText(name)} starts at data offset ${position}, past the ${size}-byte file.`,
			{ code: 'FORMAT', context: { offset, name, position: String(position) } },
		)
	}
	return [{ name, dimensions, format, offset: Number(position) }, start + rank * 8 + 12]
}

/**
 * Reads a GGUF header's run of tensor records.
 *
 * @param view - The header bytes
 * @param offset - The byte the first record starts at
 * @param count - The number of records
 * @param size - The file's length in bytes
 * @returns The tensors, in file order, and the byte after the last record
 *
 * @example
 * ```ts
 * readGGUFTensors(view, offset, 272, size)[0].length // 272
 * ```
 */
export function readGGUFTensors(
	view: DataView,
	offset: number,
	count: number,
	size: number,
): readonly [tensors: readonly GGUFTensor[], end: number] {
	const tensors: GGUFTensor[] = []
	let position = offset
	for (let index = 0; index < count; index += 1) {
		const [tensor, end] = readGGUFTensorRecord(view, position, size)
		tensors.push(tensor)
		position = end
	}
	return [tensors, position]
}

/**
 * Resolves the tensor-data alignment a `general.alignment` value sets.
 *
 * @param value - The stored value, or undefined when the key is absent
 * @returns The alignment, `GGUF_ALIGNMENT` when absent, or undefined when the value is not a
 * positive `uint32`
 *
 * @example
 * ```ts
 * resolveAlignment(undefined) // 32
 * resolveAlignment({ encoding: 'uint32', value: 64 }) // 64
 * ```
 */
export function resolveAlignment(value: GGUFValue | undefined): number | undefined {
	if (value === undefined) return GGUF_ALIGNMENT
	return value.encoding === 'uint32' && value.value > 0 ? value.value : undefined
}

/**
 * Reads a GGUF header from bytes that start at the file's first byte.
 *
 * @remarks
 * `bytes` may hold the whole file or only a prefix. Base metadata is foreign, so the reader checks
 * only the layout: the magic, a version in `GGUF_VERSIONS`, every count against the room the file
 * has, every encoding and tensor format, the alignment, and every tensor's data against the file's
 * end. Thrown with the `FORMAT` code on the first defect; a defect of a header that runs past
 * `bytes` carries its `end` in the context, which `extractTruncation` reads. A count or length is
 * checked against the room `size` leaves before its items are read, so a file cut short inside its
 * header can refuse on a count it has no room for, without an `end`, before any item runs past it.
 *
 * @param bytes - The file's bytes, or a prefix of them
 * @param size - The file's full length in bytes. Default: `bytes.length`
 * @returns The header
 *
 * @example
 * ```ts
 * readGGUFHeader(buildGGUF(new Map(), [], new Uint8Array(0))).version // 3
 * ```
 */
export function readGGUFHeader(bytes: Uint8Array, size: number = bytes.length): GGUFHeader {
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	checkBytes(view, 0, 24)
	if (view.getUint32(0, true) !== GGUF_MAGIC) {
		throw new InferError('The file does not open with the GGUF magic bytes.', {
			code: 'FORMAT',
			context: { offset: 0, magic: view.getUint32(0, true) },
		})
	}
	const version = view.getUint32(4, true)
	if (!GGUF_VERSIONS.some((supported) => supported === version)) {
		throw new InferError(
			`The file is GGUF version ${version}; the reader reads versions ${GGUF_VERSIONS.join(' and ')}.`,
			{ code: 'FORMAT', context: { offset: 4, version } },
		)
	}
	const tensorCount = readGGUFCount(view, 8, (size - 24) / 24)
	const entryCount = readGGUFCount(view, 16, (size - 24) / 13)
	const [metadata, after] = readGGUFMetadata(view, 24, entryCount, size)
	const [tensors, end] = readGGUFTensors(view, after, tensorCount, size)
	const alignment = resolveAlignment(metadata.get(GGUF_KEYS.alignment))
	if (alignment === undefined) {
		throw new InferError(`The ${GGUF_KEYS.alignment} key does not hold a positive uint32.`, {
			code: 'FORMAT',
			context: { key: GGUF_KEYS.alignment },
		})
	}
	const offset = alignOffset(end, alignment)
	const named = new Set(tensors.map((tensor) => tensor.name))
	if (named.size !== tensors.length) {
		throw new InferError('The GGUF header names one tensor twice.', { code: 'FORMAT' })
	}
	const defect = tensors.find(
		(tensor) =>
			tensor.offset % alignment !== 0 || offset + tensor.offset + computeTensorBytes(tensor) > size,
	)
	if (defect !== undefined) {
		throw new InferError(
			`The GGUF tensor ${quoteFaultText(defect.name)} spans data bytes ${defect.offset} to ${defect.offset + computeTensorBytes(defect)}; its offset must be a multiple of ${alignment} and its data must end within the ${size - offset} bytes after the header.`,
			{
				code: 'FORMAT',
				context: { name: defect.name, offset: defect.offset, bytes: computeTensorBytes(defect) },
			},
		)
	}
	return { version, metadata, tensors, offset }
}

/**
 * Reads a GGUF header through a byte source, starting from a given prefix length.
 *
 * @remarks
 * Reads `length` bytes from the file's start and reads the header from them. When the header runs
 * past them, it reads a prefix at least twice as long, reaching the byte the header needs, and
 * reads again, up to `GGUF_HEADER_LIMIT`. Thrown with the `FORMAT` code when the header needs more
 * than that limit.
 *
 * @param source - The file's bytes
 * @param length - The prefix to read first
 * @param signal - Cancels the read; it then rejects with the `ABORT` code
 * @returns The header
 *
 * @example
 * ```ts
 * const header = await readGGUFPrefix(source, 1024)
 * ```
 */
export async function readGGUFPrefix(
	source: ByteSourceInterface,
	length: number,
	signal?: AbortSignal,
): Promise<GGUFHeader> {
	const bytes = await source.read(0, length, signal)
	const outcome = attempt(() => readGGUFHeader(bytes, source.size))
	if (outcome.success) return outcome.value
	const end = extractTruncation(outcome.error)
	if (end === undefined || length >= source.size) throw outcome.error
	if (end > GGUF_HEADER_LIMIT) {
		throw new InferError(
			`The GGUF header needs ${end} bytes, past the ${GGUF_HEADER_LIMIT}-byte header limit.`,
			{ code: 'FORMAT', context: { end, limit: GGUF_HEADER_LIMIT } },
		)
	}
	return readGGUFPrefix(source, Math.min(source.size, Math.max(end, length * 2)), signal)
}

/**
 * Reads a GGUF header through a byte source, reading only the prefix the header spans.
 *
 * @param source - The file's bytes
 * @param signal - Cancels the read; it then rejects with the `ABORT` code
 * @returns The header
 *
 * @example
 * ```ts
 * const header = await readGGUF(new MemorySource(bytes))
 * header.metadata.get('general.architecture') // { encoding: 'string', value: 'llama' }
 * ```
 */
export async function readGGUF(
	source: ByteSourceInterface,
	signal?: AbortSignal,
): Promise<GGUFHeader> {
	return readGGUFPrefix(source, Math.min(source.size, GGUF_CHUNK), signal)
}

/**
 * Reads a whole GGUF file through a byte source, digests it, and reads its header.
 *
 * @remarks
 * It reads every byte, computes the digest through `digestBytes`, refuses with the `ABORT` code,
 * naming `subject`, when the signal aborted during the read or the digest, and then reads the header
 * through `readGGUFHeader`. It rejects as the source, `digestBytes`, and `readGGUFHeader` refuse.
 *
 * @param source - The file's bytes
 * @param subject - What the read serves, named in an abort's message
 * @param signal - Cancels the read; it then rejects with the `ABORT` code
 * @returns The file's bytes, its digest, and its header
 *
 * @example
 * ```ts
 * const [bytes, digest, header] = await readGGUFFile(new MemorySource(base), 'The base load')
 * ```
 */
export async function readGGUFFile(
	source: ByteSourceInterface,
	subject: string,
	signal?: AbortSignal,
): Promise<readonly [bytes: Uint8Array<ArrayBuffer>, digest: Digest, header: GGUFHeader]> {
	const bytes = await source.read(0, source.size, signal)
	const digest = await digestBytes(bytes)
	checkSignal(signal, subject)
	return [bytes, digest, readGGUFHeader(bytes)]
}

/**
 * Widens one IEEE 754 half-precision value to a JavaScript number.
 *
 * @param bits - The value's 16 bits
 * @returns The value
 *
 * @example
 * ```ts
 * widenHalf(0x3c00) // 1
 * ```
 */
export function widenHalf(bits: number): number {
	const sign = (bits & 0x8000) === 0 ? 1 : -1
	const exponent = (bits >> 10) & 0x1f
	const fraction = bits & 0x3ff
	if (exponent === 0) return sign * fraction * 2 ** -24
	if (exponent === 31) return fraction === 0 ? sign * Infinity : Number.NaN
	return sign * (1 + fraction / 1024) * 2 ** (exponent - 15)
}

/**
 * Narrows a single-precision value's 32 bits to the 16 bits of its nearest half-precision value,
 * ties to even.
 *
 * @remarks
 * It rounds by bit arithmetic alone, as `roundHalf` rounds the same value: a magnitude that rounds to
 * 65,520 or more gives the infinity of its sign, a magnitude at or below half the smallest subnormal
 * gives the zero of its sign, an infinity keeps its sign, and NaN gives the quiet NaN `0x7e00` with
 * its sign.
 *
 * @param bits - The single-precision value's 32 bits, as an unsigned integer
 * @returns The half-precision value's 16 bits
 *
 * @example
 * ```ts
 * narrowHalf(0x3f80_0000) // 0x3c00, which is 1
 * ```
 */
export function narrowHalf(bits: number): number {
	const sign = (bits >>> 16) & 0x8000
	const exponent = (bits >>> 23) & 0xff
	const fraction = bits & 0x7f_ffff
	if (exponent === 0xff) return sign | (fraction === 0 ? 0x7c00 : 0x7e00)
	if (exponent > 142) return sign | 0x7c00
	const normal = exponent > 112
	const shift = normal ? 13 : 126 - exponent
	if (shift > 24) return sign
	const significand = normal ? ((exponent - 112) << 23) | fraction : fraction | 0x80_0000
	const quotient = significand >>> shift
	const rest = significand & ((1 << shift) - 1)
	const halfway = 1 << (shift - 1)
	const round = rest > halfway || (rest === halfway && (quotient & 1) === 1) ? 1 : 0
	return sign | (quotient + round)
}

/**
 * Reads one block's half-precision scale and refuses a scale that is infinite or NaN.
 *
 * @remarks
 * Thrown with the `FORMAT` code, naming the format and the scale's byte in the tensor's data, when
 * the half-precision value's exponent bits are all set. Any other half-precision value is finite.
 *
 * @param view - The tensor's data
 * @param offset - The byte the scale's two little-endian bytes start at, which can be odd
 * @param format - The format the block belongs to
 * @returns The scale
 *
 * @example
 * ```ts
 * readBlockScale(new DataView(Uint8Array.of(0x00, 0x3c).buffer), 0, 'Q8_0') // 1
 * ```
 */
export function readBlockScale(view: DataView, offset: number, format: GGUFFormat): number {
	const scale = widenHalf(view.getUint16(offset, true))
	if (Number.isFinite(scale)) return scale
	throw new InferError(
		`A ${format} block at data byte ${offset} stores a scale that is ${Number.isNaN(scale) ? 'NaN' : 'infinite'}; the reader refuses a non-finite scale.`,
		{ code: 'FORMAT', context: { format, offset } },
	)
}

/**
 * Reads the 6-bit scale and minimum a `Q4_K` block stores for one of its eight sub-blocks.
 *
 * @remarks
 * Follows `get_scale_min_k4` of llama.cpp: a sub-block below 4 takes the low six bits of byte
 * `index` and of byte `index + 4`; a sub-block from 4 takes the low nibble and the high nibble of
 * byte `index + 4`, and the top two bits of bytes `index - 4` and `index` as their bits 4 and 5.
 *
 * @param bytes - The data holding the block's 12 scale bytes
 * @param offset - The byte the 12 scale bytes start at
 * @param index - The sub-block, 0 to 7
 * @returns The sub-block's scale and minimum
 *
 * @example
 * ```ts
 * readScaleMin(Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), 0, 1) // [2, 6]
 * ```
 */
export function readScaleMin(
	bytes: Uint8Array,
	offset: number,
	index: number,
): readonly [scale: number, minimum: number] {
	if (index < 4) {
		return [(bytes[offset + index] ?? 0) & 63, (bytes[offset + index + 4] ?? 0) & 63]
	}
	const pair = bytes[offset + index + 4] ?? 0
	return [
		(pair & 0xf) | (((bytes[offset + index - 4] ?? 0) >> 6) << 4),
		(pair >> 4) | (((bytes[offset + index] ?? 0) >> 6) << 4),
	]
}

/**
 * Decodes the `Q8_0` blocks of a tensor's data to 32-bit floats.
 *
 * @remarks
 * Follows `dequantize_row_q8_0` of llama.cpp: each block holds a half-precision scale and 32 signed
 * bytes, and each weight is its byte times the scale, rounded to single precision. Thrown with the
 * `FORMAT` code when a scale is infinite or NaN, as `readBlockScale` states. A trailing partial
 * block is ignored; `widenTensor` refuses one.
 *
 * @param bytes - The data, from any byte offset
 * @returns A fresh array of 32 values a block
 *
 * @example
 * ```ts
 * decodeQ80(Uint8Array.of(0x00, 0x38, 1, 255, ...new Array<number>(30).fill(0)))[1] // -0.5
 * ```
 */
export function decodeQ80(bytes: Uint8Array): Float32Array<ArrayBuffer> {
	const { elements, bytes: size } = GGUF_BLOCKS.Q8_0
	const blocks = Math.floor(bytes.length / size)
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	const values = new Float32Array(blocks * elements)
	for (let block = 0; block < blocks; block += 1) {
		const start = block * size
		const scale = readBlockScale(view, start, 'Q8_0')
		for (let index = 0; index < elements; index += 1) {
			values[block * elements + index] = Math.fround(view.getInt8(start + 2 + index) * scale)
		}
	}
	return values
}

/**
 * Decodes the `Q5_0` blocks of a tensor's data to 32-bit floats.
 *
 * @remarks
 * Follows `dequantize_row_q5_0` of llama.cpp: each block holds a half-precision scale, a 32-bit word
 * of fifth bits, and 16 bytes of nibbles. Weight `j` of the first 16 takes the low nibble of byte
 * `j` and bit `j` of the word, and weight `j + 16` the high nibble and bit `j + 16`; each weight is
 * its five bits less 16, times the scale, rounded to single precision. Thrown and trailing bytes as
 * `decodeQ80` states.
 *
 * @param bytes - The data, from any byte offset
 * @returns A fresh array of 32 values a block
 *
 * @example
 * ```ts
 * decodeQ50(new Uint8Array(22)).length // 32
 * ```
 */
export function decodeQ50(bytes: Uint8Array): Float32Array<ArrayBuffer> {
	const { elements, bytes: size } = GGUF_BLOCKS.Q5_0
	const blocks = Math.floor(bytes.length / size)
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	const values = new Float32Array(blocks * elements)
	for (let block = 0; block < blocks; block += 1) {
		const start = block * size
		const scale = readBlockScale(view, start, 'Q5_0')
		const fifths = view.getUint32(start + 2, true)
		for (let index = 0; index < 16; index += 1) {
			const packed = view.getUint8(start + 6 + index)
			const low = ((packed & 0xf) | (((fifths >>> index) << 4) & 0x10)) - 16
			const high = ((packed >> 4) | ((fifths >>> (index + 12)) & 0x10)) - 16
			values[block * elements + index] = Math.fround(low * scale)
			values[block * elements + index + 16] = Math.fround(high * scale)
		}
	}
	return values
}

/**
 * Decodes the `Q4_K` blocks of a tensor's data to 32-bit floats.
 *
 * @remarks
 * Follows `dequantize_row_q4_K` of llama.cpp: each block holds two half-precision scales, 12 bytes
 * of sub-block scales and minimums, and 128 bytes of nibbles. Each run of 64 weights takes two
 * sub-blocks from `readScaleMin`, its first 32 weights from the low nibbles and its last 32 from the
 * high nibbles. A weight is the sub-block's scale times the nibble, less the sub-block's minimum,
 * each product and the difference rounded to single precision. Thrown and trailing bytes as
 * `decodeQ80` states, for either scale.
 *
 * @param bytes - The data, from any byte offset
 * @returns A fresh array of 256 values a block
 *
 * @example
 * ```ts
 * decodeQ4K(new Uint8Array(144)).length // 256
 * ```
 */
export function decodeQ4K(bytes: Uint8Array): Float32Array<ArrayBuffer> {
	const { elements, bytes: size } = GGUF_BLOCKS.Q4_K
	const blocks = Math.floor(bytes.length / size)
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	const values = new Float32Array(blocks * elements)
	for (let block = 0; block < blocks; block += 1) {
		const start = block * size
		const scale = readBlockScale(view, start, 'Q4_K')
		const minimum = readBlockScale(view, start + 2, 'Q4_K')
		for (let run = 0; run < 4; run += 1) {
			const [lowScale, lowMinimum] = readScaleMin(bytes, start + 4, 2 * run)
			const [highScale, highMinimum] = readScaleMin(bytes, start + 4, 2 * run + 1)
			const lowStep = Math.fround(scale * lowScale)
			const lowShift = Math.fround(minimum * lowMinimum)
			const highStep = Math.fround(scale * highScale)
			const highShift = Math.fround(minimum * highMinimum)
			for (let lane = 0; lane < 32; lane += 1) {
				const packed = view.getUint8(start + 16 + run * 32 + lane)
				const target = block * elements + run * 64 + lane
				values[target] = Math.fround(Math.fround(lowStep * (packed & 0xf)) - lowShift)
				values[target + 32] = Math.fround(Math.fround(highStep * (packed >> 4)) - highShift)
			}
		}
	}
	return values
}

/**
 * Decodes the `Q6_K` blocks of a tensor's data to 32-bit floats.
 *
 * @remarks
 * Follows `dequantize_row_q6_K` of llama.cpp: each block holds 128 bytes of low nibbles, 64 bytes of
 * high bit pairs, sixteen signed sub-block scales, and a half-precision scale. Each run of 128
 * weights takes lane `l` of four weights, `l`, `l + 32`, `l + 64`, and `l + 96`, each from a nibble
 * of a byte of `ql` and a pair of bits of byte `l` of `qh`, less 32; a weight is the sub-block scale
 * times the block scale, rounded to single precision, times that value, rounded again. Thrown and
 * trailing bytes as `decodeQ80` states.
 *
 * @param bytes - The data, from any byte offset
 * @returns A fresh array of 256 values a block
 *
 * @example
 * ```ts
 * decodeQ6K(new Uint8Array(210)).length // 256
 * ```
 */
export function decodeQ6K(bytes: Uint8Array): Float32Array<ArrayBuffer> {
	const { elements, bytes: size } = GGUF_BLOCKS.Q6_K
	const blocks = Math.floor(bytes.length / size)
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	const values = new Float32Array(blocks * elements)
	for (let block = 0; block < blocks; block += 1) {
		const start = block * size
		const scale = readBlockScale(view, start + 208, 'Q6_K')
		for (let half = 0; half < 2; half += 1) {
			const nibbles = start + half * 64
			const pairs = start + 128 + half * 32
			const scales = start + 192 + half * 8
			for (let lane = 0; lane < 32; lane += 1) {
				const first = view.getUint8(nibbles + lane)
				const second = view.getUint8(nibbles + lane + 32)
				const bits = view.getUint8(pairs + lane)
				const section = lane >> 4
				const target = block * elements + half * 128 + lane
				const one = ((first & 0xf) | (((bits >> 0) & 3) << 4)) - 32
				const two = ((second & 0xf) | (((bits >> 2) & 3) << 4)) - 32
				const three = ((first >> 4) | (((bits >> 4) & 3) << 4)) - 32
				const four = ((second >> 4) | (((bits >> 6) & 3) << 4)) - 32
				values[target] = Math.fround(Math.fround(scale * view.getInt8(scales + section)) * one)
				values[target + 32] = Math.fround(
					Math.fround(scale * view.getInt8(scales + section + 2)) * two,
				)
				values[target + 64] = Math.fround(
					Math.fround(scale * view.getInt8(scales + section + 4)) * three,
				)
				values[target + 96] = Math.fround(
					Math.fround(scale * view.getInt8(scales + section + 6)) * four,
				)
			}
		}
	}
	return values
}

/**
 * Widens a tensor's little-endian data of a stored format into 32-bit floats.
 *
 * @remarks
 * A BF16 value is the high half of an f32, so it widens exactly. A BF16 or F16 tensor is read
 * through a `Uint16Array` view of its bytes when they start at an even offset and `LITTLE_ENDIAN`
 * holds, and byte by byte otherwise; both reads give the same values. A `Q5_0`, `Q8_0`, `Q4_K`, or
 * `Q6_K` tensor decodes block by block through `decodeQ50`, `decodeQ80`, `decodeQ4K`, or `decodeQ6K`,
 * from any byte offset, and a block with an infinite or NaN scale refuses with the `FORMAT` code.
 * Thrown with the `ARGUMENT` code when the byte count is not a whole number of blocks.
 *
 * @param bytes - The tensor's data
 * @param format - The format the data is stored in
 * @returns A fresh array of the tensor's values
 *
 * @example
 * ```ts
 * widenTensor(Uint8Array.of(0x80, 0x3f), 'BF16') // Float32Array [1]
 * ```
 */
export function widenTensor(bytes: Uint8Array, format: GGUFFormat): Float32Array<ArrayBuffer> {
	const width = GGUF_BLOCKS[format].bytes
	if (bytes.length % width !== 0) {
		throw new InferError(
			`A ${format} tensor's data is a multiple of ${width} bytes; it received ${bytes.length}.`,
			{ code: 'ARGUMENT', context: { format, bytes: bytes.length } },
		)
	}
	if (format === 'Q5_0') return decodeQ50(bytes)
	if (format === 'Q8_0') return decodeQ80(bytes)
	if (format === 'Q4_K') return decodeQ4K(bytes)
	if (format === 'Q6_K') return decodeQ6K(bytes)
	const count = bytes.length / width
	const values = new Float32Array(count)
	if (format === 'F32') {
		const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
		for (let index = 0; index < count; index += 1) {
			values[index] = view.getFloat32(4 * index, true)
		}
		return values
	}
	const halves: Uint16Array =
		LITTLE_ENDIAN && bytes.byteOffset % 2 === 0
			? new Uint16Array(bytes.buffer, bytes.byteOffset, count)
			: Uint16Array.from(
					{ length: count },
					(_, index) => (bytes[2 * index] ?? 0) | ((bytes[2 * index + 1] ?? 0) << 8),
				)
	if (format === 'BF16') {
		const bits = new Uint32Array(values.buffer)
		for (let index = 0; index < count; index += 1) {
			bits[index] = (halves[index] ?? 0) << 16
		}
		return values
	}
	for (let index = 0; index < count; index += 1) {
		values[index] = widenHalf(halves[index] ?? 0)
	}
	return values
}

/**
 * Reads one tensor of a GGUF file through a byte source and widens it to 32-bit floats.
 *
 * @remarks
 * Reads the tensor's `computeTensorBytes` bytes and decodes them as `widenTensor` states, so a
 * `Q5_0`, `Q8_0`, `Q4_K`, or `Q6_K` tensor returns the values its dequantizer gives.
 *
 * @param source - The file's bytes
 * @param header - The file's header
 * @param tensor - One of the header's tensors
 * @param signal - Cancels the read; it then rejects with the `ABORT` code
 * @returns A fresh array of the tensor's values
 *
 * @example
 * ```ts
 * const norm = await readGGUFTensor(source, header, header.tensors[1])
 * ```
 */
export async function readGGUFTensor(
	source: ByteSourceInterface,
	header: GGUFHeader,
	tensor: GGUFTensor,
	signal?: AbortSignal,
): Promise<Float32Array<ArrayBuffer>> {
	const bytes = await source.read(header.offset + tensor.offset, computeTensorBytes(tensor), signal)
	return widenTensor(bytes, tensor.format)
}

/**
 * Joins byte arrays end to end into one fresh array.
 *
 * @param parts - The arrays, in order
 * @returns Their bytes, concatenated
 *
 * @example
 * ```ts
 * joinBytes([Uint8Array.of(1), Uint8Array.of(2, 3)]) // Uint8Array [1, 2, 3]
 * ```
 */
export function joinBytes(parts: readonly Uint8Array[]): Uint8Array<ArrayBuffer> {
	const bytes = new Uint8Array(parts.reduce((total, part) => total + part.length, 0))
	let position = 0
	for (let index = 0; index < parts.length; index += 1) {
		const part = parts[index] ?? new Uint8Array(0)
		bytes.set(part, position)
		position += part.length
	}
	return bytes
}

/**
 * Checks that a number fits a GGUF number encoding.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when an integer encoding receives a value that is not an integer
 * within its bounds. A float encoding takes every number.
 *
 * @param encoding - The encoding
 * @param value - The number to store
 *
 * @example
 * ```ts
 * checkGGUFNumber('uint8', 256) // throws InferError { code: 'ARGUMENT' }
 * ```
 */
export function checkGGUFNumber(encoding: GGUFNumberEncoding, value: number): void {
	if (encoding === 'float32' || encoding === 'float64') return
	const [lowest, highest] = GGUF_INTEGER_BOUNDS[encoding]
	if (Number.isInteger(value) && value >= lowest && value <= highest) return
	throw new InferError(
		`A ${encoding} value is an integer from ${lowest} to ${highest}; it received ${String(value)}.`,
		{ code: 'ARGUMENT', context: { encoding, value } },
	)
}

/**
 * Encodes numbers in one GGUF number encoding, little-endian, end to end.
 *
 * @param encoding - The encoding
 * @param values - The numbers; each must fit the encoding
 * @returns The encoded bytes
 *
 * @example
 * ```ts
 * encodeGGUFNumbers('uint16', [1, 2]) // Uint8Array [1, 0, 2, 0]
 * ```
 */
export function encodeGGUFNumbers(
	encoding: GGUFNumberEncoding,
	values: readonly number[],
): Uint8Array<ArrayBuffer> {
	const width = GGUF_ENCODING_BYTES[encoding]
	const bytes = new Uint8Array(width * values.length)
	const view = new DataView(bytes.buffer)
	for (let index = 0; index < values.length; index += 1) {
		const value = values[index] ?? 0
		checkGGUFNumber(encoding, value)
		const offset = index * width
		switch (encoding) {
			case 'uint8':
				view.setUint8(offset, value)
				break
			case 'int8':
				view.setInt8(offset, value)
				break
			case 'uint16':
				view.setUint16(offset, value, true)
				break
			case 'int16':
				view.setInt16(offset, value, true)
				break
			case 'uint32':
				view.setUint32(offset, value, true)
				break
			case 'int32':
				view.setInt32(offset, value, true)
				break
			case 'float32':
				view.setFloat32(offset, value, true)
				break
			case 'float64':
				view.setFloat64(offset, value, true)
				break
		}
	}
	return bytes
}

/**
 * Encodes 64-bit integers in one GGUF 64-bit encoding, little-endian, end to end.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when a value falls outside the encoding's bounds.
 *
 * @param encoding - The encoding
 * @param values - The integers
 * @returns The encoded bytes
 *
 * @example
 * ```ts
 * encodeGGUFBigInts('uint64', [1n]) // Uint8Array [1, 0, 0, 0, 0, 0, 0, 0]
 * ```
 */
export function encodeGGUFBigInts(
	encoding: GGUFBigIntEncoding,
	values: readonly bigint[],
): Uint8Array<ArrayBuffer> {
	const [lowest, highest] = GGUF_BIGINT_BOUNDS[encoding]
	const outside = values.find((value) => value < lowest || value > highest)
	if (outside !== undefined) {
		throw new InferError(
			`A ${encoding} value is from ${lowest} to ${highest}; it received ${outside}.`,
			{ code: 'ARGUMENT', context: { encoding, value: String(outside) } },
		)
	}
	const bytes = new Uint8Array(8 * values.length)
	const view = new DataView(bytes.buffer)
	for (let index = 0; index < values.length; index += 1) {
		if (encoding === 'uint64') view.setBigUint64(index * 8, values[index] ?? 0n, true)
		else view.setBigInt64(index * 8, values[index] ?? 0n, true)
	}
	return bytes
}

/**
 * Encodes one GGUF string: its 64-bit UTF-8 byte length, then its UTF-8 bytes.
 *
 * @param text - The text
 * @returns The encoded bytes
 *
 * @example
 * ```ts
 * encodeGGUFString('GG') // Uint8Array [2, 0, 0, 0, 0, 0, 0, 0, 71, 71]
 * ```
 */
export function encodeGGUFString(text: string): Uint8Array<ArrayBuffer> {
	const body = UTF8_ENCODER.encode(text)
	return joinBytes([encodeGGUFBigInts('uint64', [BigInt(body.length)]), body])
}

/**
 * Encodes one GGUF metadata value: its encoding identifier, then its payload.
 *
 * @remarks
 * An array's payload is its element encoding identifier, its 64-bit count, and its elements.
 * Thrown with the `ARGUMENT` code when a number does not fit its encoding.
 *
 * @param value - The value
 * @returns The encoded bytes
 *
 * @example
 * ```ts
 * encodeGGUFValue({ encoding: 'uint8', value: 7 }) // Uint8Array [0, 0, 0, 0, 7]
 * ```
 */
export function encodeGGUFValue(value: GGUFValue): Uint8Array<ArrayBuffer> {
	const code = encodeGGUFNumbers('uint32', [GGUF_ENCODINGS[value.encoding]])
	switch (value.encoding) {
		case 'string':
			return joinBytes([code, encodeGGUFString(value.value)])
		case 'bool':
			return joinBytes([code, Uint8Array.of(value.value ? 1 : 0)])
		case 'uint64':
		case 'int64':
			return joinBytes([code, encodeGGUFBigInts(value.encoding, [value.value])])
		case 'array':
			return joinBytes([code, encodeGGUFArray(value)])
		default:
			return joinBytes([code, encodeGGUFNumbers(value.encoding, [value.value])])
	}
}

/**
 * Encodes a GGUF array value's payload: its element encoding identifier, its 64-bit count, and its
 * elements.
 *
 * @param value - The array value
 * @returns The encoded payload
 *
 * @example
 * ```ts
 * encodeGGUFArray({ encoding: 'array', element: 'bool', value: [true] }).length // 13
 * ```
 */
export function encodeGGUFArray(
	value: Extract<GGUFValue, { readonly encoding: 'array' }>,
): Uint8Array<ArrayBuffer> {
	const head = joinBytes([
		encodeGGUFNumbers('uint32', [GGUF_ENCODINGS[value.element]]),
		encodeGGUFBigInts('uint64', [BigInt(value.value.length)]),
	])
	switch (value.element) {
		case 'string':
			return joinBytes([head, ...value.value.map((text) => encodeGGUFString(text))])
		case 'bool':
			return joinBytes([head, Uint8Array.from(value.value, (flag) => (flag ? 1 : 0))])
		case 'uint64':
		case 'int64':
			return joinBytes([head, encodeGGUFBigInts(value.element, value.value)])
		default:
			return joinBytes([head, encodeGGUFNumbers(value.element, value.value)])
	}
}

/**
 * Encodes one GGUF tensor record: its name, its dimension count and extents, its format identifier,
 * and its data offset.
 *
 * @param tensor - The tensor record
 * @returns The encoded bytes
 *
 * @example
 * ```ts
 * encodeGGUFTensor({ name: 'a', dimensions: [2], format: 'F32', offset: 0 }).length // 37
 * ```
 */
export function encodeGGUFTensor(tensor: GGUFTensor): Uint8Array<ArrayBuffer> {
	return joinBytes([
		encodeGGUFString(tensor.name),
		encodeGGUFNumbers('uint32', [tensor.dimensions.length]),
		encodeGGUFBigInts(
			'uint64',
			tensor.dimensions.map((extent) => BigInt(extent)),
		),
		encodeGGUFNumbers('uint32', [GGUF_FORMATS[tensor.format]]),
		encodeGGUFBigInts('uint64', [BigInt(tensor.offset)]),
	])
}

/**
 * Finds the first tensor, in data order, whose data begins before the data of the tensor before it
 * ends.
 *
 * @remarks
 * It orders the tensors by `offset` with a stable sort, so tensors at one offset keep their order,
 * and reads each tensor's data length through `computeTensorBytes`.
 *
 * @param tensors - The tensor records
 * @returns The overlapping tensor, or undefined when no two tensors' data overlap
 *
 * @example
 * ```ts
 * findTensorOverlap([
 * 	{ name: 'a', dimensions: [4], format: 'F32', offset: 0 },
 * 	{ name: 'b', dimensions: [4], format: 'F32', offset: 8 },
 * ])?.name // 'b'
 * ```
 */
export function findTensorOverlap(tensors: readonly GGUFTensor[]): GGUFTensor | undefined {
	const ordered = tensors.toSorted((one, two) => one.offset - two.offset)
	return ordered.find((tensor, index) => {
		const prior = ordered[index - 1]
		return prior !== undefined && prior.offset + computeTensorBytes(prior) > tensor.offset
	})
}

/**
 * Checks the tensor records a GGUF file will carry against the data they index.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when two tensors share a name, a tensor has a dimension count
 * outside 1 to `GGUF_DIMENSION_LIMIT` or an extent that is not a positive safe integer, an innermost
 * extent holds a partial block of the tensor's format, an offset is not a non-negative multiple of
 * the alignment, a tensor's data ends past the data, or two tensors' data overlap.
 *
 * @param tensors - The tensor records
 * @param size - The data's length in bytes
 * @param alignment - The file's tensor alignment
 *
 * @example
 * ```ts
 * checkGGUFTensors([{ name: 'a', dimensions: [2], format: 'F32', offset: 4 }], 16, 32) // throws, misaligned
 * ```
 */
export function checkGGUFTensors(
	tensors: readonly GGUFTensor[],
	size: number,
	alignment: number,
): void {
	if (new Set(tensors.map((tensor) => tensor.name)).size !== tensors.length) {
		throw new InferError('A GGUF file names each tensor once; two tensors share a name.', {
			code: 'ARGUMENT',
		})
	}
	const defect = tensors.find(
		(tensor) =>
			tensor.dimensions.length < 1 ||
			tensor.dimensions.length > GGUF_DIMENSION_LIMIT ||
			!tensor.dimensions.every((extent) => Number.isSafeInteger(extent) && extent > 0) ||
			!matchesBlocks(tensor.dimensions, tensor.format) ||
			!Number.isSafeInteger(tensor.offset) ||
			tensor.offset < 0 ||
			tensor.offset % alignment !== 0 ||
			tensor.offset + computeTensorBytes(tensor) > size,
	)
	if (defect !== undefined) {
		throw new InferError(
			`The tensor ${quoteFaultText(defect.name)} needs 1 to ${GGUF_DIMENSION_LIMIT} positive extents, an innermost extent of whole ${defect.format} blocks of ${GGUF_BLOCKS[defect.format].elements} elements, and an offset that is a multiple of ${alignment} whose data ends within the ${size} data bytes.`,
			{
				code: 'ARGUMENT',
				context: { name: defect.name, dimensions: defect.dimensions, offset: defect.offset },
			},
		)
	}
	const overlap = findTensorOverlap(tensors)
	if (overlap !== undefined) {
		throw new InferError(
			`The tensor ${quoteFaultText(overlap.name)} overlaps the tensor before it.`,
			{
				code: 'ARGUMENT',
				context: { name: overlap.name, offset: overlap.offset },
			},
		)
	}
}

/**
 * Builds the bytes of a GGUF file from its metadata, its tensor records, and its tensor data.
 *
 * @remarks
 * Writes version `GGUF_VERSION`: the header, zero padding to the alignment `general.alignment`
 * sets, then `data`. Each tensor's `offset` indexes `data`, so `readGGUFHeader` of the result
 * returns the same metadata and tensors. Thrown with the `ARGUMENT` code when `general.alignment` is
 * not a positive `uint32`, a number does not fit its encoding, or a tensor record does not fit
 * `data` as `checkGGUFTensors` states.
 *
 * @param metadata - The metadata values by key, in the order to write them
 * @param tensors - The tensor records, in the order to write them
 * @param data - The tensor data the records index
 * @returns The file's bytes
 *
 * @example
 * ```ts
 * const bytes = buildGGUF(
 * 	new Map([['general.architecture', { encoding: 'string', value: 'llama' }]]),
 * 	[{ name: 'output_norm.weight', dimensions: [2], format: 'F32', offset: 0 }],
 * 	new Uint8Array(new Float32Array([1, 2]).buffer),
 * )
 * readGGUFHeader(bytes).tensors[0].name // 'output_norm.weight'
 * ```
 */
export function buildGGUF(
	metadata: ReadonlyMap<string, GGUFValue>,
	tensors: readonly GGUFTensor[],
	data: Uint8Array,
): Uint8Array<ArrayBuffer> {
	const alignment = resolveAlignment(metadata.get(GGUF_KEYS.alignment))
	if (alignment === undefined) {
		throw new InferError(`The ${GGUF_KEYS.alignment} key holds a positive uint32 when present.`, {
			code: 'ARGUMENT',
			context: { key: GGUF_KEYS.alignment },
		})
	}
	checkGGUFTensors(tensors, data.length, alignment)
	const header = joinBytes([
		encodeGGUFNumbers('uint32', [GGUF_MAGIC, GGUF_VERSION]),
		encodeGGUFBigInts('uint64', [BigInt(tensors.length), BigInt(metadata.size)]),
		...Array.from(metadata, ([key, value]) =>
			joinBytes([encodeGGUFString(key), encodeGGUFValue(value)]),
		),
		...tensors.map((tensor) => encodeGGUFTensor(tensor)),
	])
	const offset = alignOffset(header.length, alignment)
	const bytes = new Uint8Array(offset + data.length)
	bytes.set(header, 0)
	bytes.set(data, offset)
	return bytes
}

/**
 * Throws an infer error with the `FORMAT` code naming a required metadata key a file lacks.
 *
 * @param value - The value read for the key, or undefined when absent
 * @param key - The key
 * @returns The value, when present
 *
 * @example
 * ```ts
 * requireMetadata(readMetadataInteger(metadata, 'llama.block_count'), 'llama.block_count') // 30
 * ```
 */
export function requireMetadata<T>(value: T | undefined, key: string): T {
	if (value !== undefined) return value
	throw new InferError(`The file lacks the ${quoteFaultText(key)} metadata key.`, {
		code: 'FORMAT',
		context: { key },
	})
}

/**
 * Reads a metadata value stored in an integer encoding.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the key holds another encoding or a 64-bit value past
 * `Number.MAX_SAFE_INTEGER`.
 *
 * @param metadata - The file's metadata
 * @param key - The key to read
 * @returns The integer, or undefined when the key is absent
 *
 * @example
 * ```ts
 * readMetadataInteger(metadata, 'llama.block_count') // 30
 * ```
 */
export function readMetadataInteger(
	metadata: ReadonlyMap<string, GGUFValue>,
	key: string,
): number | undefined {
	const value = metadata.get(key)
	if (value === undefined) return undefined
	switch (value.encoding) {
		case 'uint8':
		case 'int8':
		case 'uint16':
		case 'int16':
		case 'uint32':
		case 'int32':
			return value.value
		case 'uint64':
		case 'int64':
			if (Number.isSafeInteger(Number(value.value))) return Number(value.value)
			break
		default:
			break
	}
	throw new InferError(
		`The ${quoteFaultText(key)} metadata key holds a ${value.encoding} value; it holds a safe integer.`,
		{ code: 'FORMAT', context: { key, encoding: value.encoding } },
	)
}

/**
 * Reads a metadata value stored in a number encoding, integer or float.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the key holds another encoding.
 *
 * @param metadata - The file's metadata
 * @param key - The key to read
 * @returns The number, or undefined when the key is absent
 *
 * @example
 * ```ts
 * readMetadataNumber(metadata, 'llama.rope.freq_base') // 100000
 * ```
 */
export function readMetadataNumber(
	metadata: ReadonlyMap<string, GGUFValue>,
	key: string,
): number | undefined {
	const value = metadata.get(key)
	if (value?.encoding === 'float32' || value?.encoding === 'float64') return value.value
	return readMetadataInteger(metadata, key)
}

/**
 * Reads a metadata value stored as a string.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the key holds another encoding.
 *
 * @param metadata - The file's metadata
 * @param key - The key to read
 * @returns The string, or undefined when the key is absent
 *
 * @example
 * ```ts
 * readMetadataString(metadata, 'general.architecture') // 'llama'
 * ```
 */
export function readMetadataString(
	metadata: ReadonlyMap<string, GGUFValue>,
	key: string,
): string | undefined {
	const value = metadata.get(key)
	if (value === undefined || value.encoding === 'string') return value?.value
	throw new InferError(
		`The ${quoteFaultText(key)} metadata key holds a ${value.encoding} value; it holds a string.`,
		{ code: 'FORMAT', context: { key, encoding: value.encoding } },
	)
}

/**
 * Reads a metadata value stored as a boolean.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the key holds another encoding.
 *
 * @param metadata - The file's metadata
 * @param key - The key to read
 * @returns The boolean, or undefined when the key is absent
 *
 * @example
 * ```ts
 * readMetadataBoolean(metadata, 'tokenizer.ggml.add_bos_token') // false
 * ```
 */
export function readMetadataBoolean(
	metadata: ReadonlyMap<string, GGUFValue>,
	key: string,
): boolean | undefined {
	const value = metadata.get(key)
	if (value === undefined || value.encoding === 'bool') return value?.value
	throw new InferError(
		`The ${quoteFaultText(key)} metadata key holds a ${value.encoding} value; it holds a bool.`,
		{ code: 'FORMAT', context: { key, encoding: value.encoding } },
	)
}

/**
 * Reads a metadata value stored as an array of strings.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the key holds another encoding.
 *
 * @param metadata - The file's metadata
 * @param key - The key to read
 * @returns The strings, or undefined when the key is absent
 *
 * @example
 * ```ts
 * readMetadataStrings(metadata, 'tokenizer.ggml.tokens')?.length // 49152
 * ```
 */
export function readMetadataStrings(
	metadata: ReadonlyMap<string, GGUFValue>,
	key: string,
): readonly string[] | undefined {
	const value = metadata.get(key)
	if (value === undefined) return undefined
	if (value.encoding === 'array' && value.element === 'string') return value.value
	throw new InferError(
		`The ${quoteFaultText(key)} metadata key holds a ${value.encoding} value; it holds an array of strings.`,
		{ code: 'FORMAT', context: { key, encoding: value.encoding } },
	)
}

/**
 * Reads a metadata value stored as an array of integers.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the key holds another encoding, or a 64-bit element past
 * `Number.MAX_SAFE_INTEGER`.
 *
 * @param metadata - The file's metadata
 * @param key - The key to read
 * @returns The integers, or undefined when the key is absent
 *
 * @example
 * ```ts
 * readMetadataIntegers(metadata, 'tokenizer.ggml.token_type')?.[0] // 3
 * ```
 */
export function readMetadataIntegers(
	metadata: ReadonlyMap<string, GGUFValue>,
	key: string,
): readonly number[] | undefined {
	const value = metadata.get(key)
	if (value === undefined) return undefined
	if (value.encoding === 'array') {
		switch (value.element) {
			case 'uint8':
			case 'int8':
			case 'uint16':
			case 'int16':
			case 'uint32':
			case 'int32':
				return value.value
			case 'uint64':
			case 'int64':
				if (value.value.every((element) => Number.isSafeInteger(Number(element)))) {
					return value.value.map((element) => Number(element))
				}
				break
			default:
				break
		}
	}
	throw new InferError(
		`The ${quoteFaultText(key)} metadata key holds a ${value.encoding} value; it holds an array of safe integers.`,
		{ code: 'FORMAT', context: { key, encoding: value.encoding } },
	)
}

/**
 * Reads a metadata value stored as an array of booleans.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the key holds another encoding.
 *
 * @param metadata - The file's metadata
 * @param key - The key to read
 * @returns The booleans, or undefined when the key is absent
 *
 * @example
 * ```ts
 * readMetadataBooleans(metadata, 'qwen35.attention.recurrent_layers')?.length // 24
 * ```
 */
export function readMetadataBooleans(
	metadata: ReadonlyMap<string, GGUFValue>,
	key: string,
): readonly boolean[] | undefined {
	const value = metadata.get(key)
	if (value === undefined) return undefined
	if (value.encoding === 'array' && value.element === 'bool') return value.value
	throw new InferError(
		`The ${quoteFaultText(key)} metadata key holds a ${value.encoding} value; it holds an array of bools.`,
		{ code: 'FORMAT', context: { key, encoding: value.encoding } },
	)
}

/**
 * Renders the metadata key a decoder family's file holds a shape member under.
 *
 * @example
 * ```ts
 * renderArchitectureKey('qwen35', 'layers') // 'qwen35.block_count'
 * ```
 */
export function renderArchitectureKey(
	family: ArchitectureFamily,
	name: keyof typeof ARCHITECTURE_KEYS,
): string {
	return `${family}.${ARCHITECTURE_KEYS[name]}`
}

/**
 * Reads the decoder family a base file's `general.architecture` names.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the key is missing, holds another encoding, or names no
 * `ARCHITECTURE_FAMILIES` key.
 *
 * @param metadata - The base file's metadata
 * @returns The family
 *
 * @example
 * ```ts
 * readFamily(header.metadata) // 'qwen35'
 * ```
 */
export function readFamily(metadata: ReadonlyMap<string, GGUFValue>): ArchitectureFamily {
	const name = requireMetadata(
		readMetadataString(metadata, GGUF_KEYS.architecture),
		GGUF_KEYS.architecture,
	)
	if (keyOf(ARCHITECTURE_FAMILIES)(name)) return name
	throw new InferError(
		`The file's architecture is ${quoteFaultText(name)}; the runtime reads ${Object.keys(
			ARCHITECTURE_FAMILIES,
		)
			.map((family) => JSON.stringify(family))
			.join(' and ')}.`,
		{ code: 'FORMAT', context: { key: GGUF_KEYS.architecture } },
	)
}

/**
 * Reads a required integer a decoder family's file holds under a family-prefixed key.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the key is missing or holds another encoding.
 *
 * @param metadata - The base file's metadata
 * @param family - The decoder family
 * @param name - The shape member
 * @returns The integer
 *
 * @example
 * ```ts
 * readArchitectureInteger(metadata, 'qwen35', 'layers') // 24
 * ```
 */
export function readArchitectureInteger(
	metadata: ReadonlyMap<string, GGUFValue>,
	family: ArchitectureFamily,
	name: keyof typeof ARCHITECTURE_KEYS,
): number {
	const key = renderArchitectureKey(family, name)
	return requireMetadata(readMetadataInteger(metadata, key), key)
}

/**
 * Reads the shape of a `qwen35` file's gated delta blocks from its metadata.
 *
 * @remarks
 * Every key `DeltaBlock` mirrors is required. Thrown with the `FORMAT` code when one is missing or
 * holds another encoding, a count is not positive, `keys` does not divide `values`, the heads' inner
 * width passes `width`, or `ssm.inner_size` is not that inner width.
 *
 * @param metadata - The base file's metadata
 * @param width - The inner width of each feed-forward block, whose rows hold the gated heads
 * @returns The delta blocks' shape
 *
 * @example
 * ```ts
 * readDeltaBlock(header.metadata, 3584).interval // 4
 * ```
 */
export function readDeltaBlock(
	metadata: ReadonlyMap<string, GGUFValue>,
	width: number,
): DeltaBlock {
	const delta: DeltaBlock = {
		interval: readArchitectureInteger(metadata, 'qwen35', 'interval'),
		keys: readArchitectureInteger(metadata, 'qwen35', 'keys'),
		values: readArchitectureInteger(metadata, 'qwen35', 'values'),
		head: readArchitectureInteger(metadata, 'qwen35', 'state'),
		taps: readArchitectureInteger(metadata, 'qwen35', 'taps'),
	}
	const inner = readArchitectureInteger(metadata, 'qwen35', 'inner')
	if (
		!Object.values({ ...delta }).every((count) => count > 0) ||
		delta.values % delta.keys !== 0 ||
		delta.values * delta.head > width ||
		delta.values * delta.head !== inner
	) {
		throw new InferError(
			'The qwen35 metadata describes no delta block the runtime reads: each count is positive, the key heads divide the value heads, and the value heads span the inner size, which the feed-forward width holds.',
			{ code: 'FORMAT', context: { ...delta, inner, width } },
		)
	}
	return delta
}

/**
 * Reads how many rotary pairs turn by each axis of a `RotaryPosition`, from a family's
 * `rope.dimension_sections` metadata key.
 *
 * @remarks
 * The key holds four counts, time, row, column, and a fourth axis llama.cpp keeps for the vision
 * encoder, as `ggml_rope_multi` reads them. Thrown with the `FORMAT` code when the key holds another
 * encoding, another number of counts, a count that is no non-negative integer, no positive count
 * among the first three, or counts whose sum passes half the rotary width.
 *
 * @param metadata - The base file's metadata
 * @param family - The decoder family whose prefix the key carries
 * @param rotary - The rotary width, `rope.dimension_count`
 * @returns The four counts, or undefined when the key is absent
 *
 * @example
 * ```ts
 * readRotarySections(header.metadata, 'qwen35', 64) // [11, 11, 10, 0], for Qwen3.5-0.8B
 * ```
 */
export function readRotarySections(
	metadata: ReadonlyMap<string, GGUFValue>,
	family: ArchitectureFamily,
	rotary: number,
): readonly number[] | undefined {
	const key = `${family}.${ROTARY_SECTIONS}`
	const sections = readMetadataIntegers(metadata, key)
	if (sections === undefined) return undefined
	const sum = sections.reduce((total, count) => total + count, 0)
	if (
		sections.length !== 4 ||
		!sections.every((count) => Number.isInteger(count) && count >= 0) ||
		!sections.slice(0, 3).some((count) => count > 0) ||
		sum > rotary / 2
	) {
		throw new InferError(
			`The ${quoteFaultText(key)} metadata key holds ${sections.length} counts summing to ${sum}; it holds four non-negative integers, one of the first three positive, summing to at most ${rotary / 2} rotary pairs.`,
			{ code: 'FORMAT', context: { key, length: sections.length, sum } },
		)
	}
	return Object.freeze(Array.from(sections))
}

/**
 * Reads a decoder's shape from a base file's `general.architecture` and family-prefixed metadata.
 *
 * @remarks
 * Base metadata is foreign, so only the keys `Architecture` mirrors, and the keys that state a fact
 * its members imply, are read and checked. `groups` defaults to `queries`, `vocabulary` to the token
 * count of `tokenizer.ggml.tokens`, and `theta` to `LLAMA_THETA`, as llama.cpp reads them.
 *
 * In the `llama` family the head is `dimension / queries` and rotates whole. In the `qwen35` family
 * `attention.key_length`, `attention.value_length`, `rope.dimension_count`, and the keys
 * `readDeltaBlock` reads are required, and `layers` is `block_count` less `nextn_predict_layers`,
 * which leaves out the multi-token-prediction blocks a file appends. A file that lists its
 * `attention.recurrent_layers` lists one flag for each of its blocks: those `computeMixers` derives
 * from the interval, and `false` for each block left out.
 *
 * Thrown with the `FORMAT` code when `general.architecture` names another family, a required key is
 * missing or holds another encoding, a count is not positive, the query heads do not divide a `llama`
 * width into an even head, the key-value heads do not divide the query heads, a `qwen35` file's
 * rotary width is odd or passes its head, its value heads are not as wide as its key heads, its delta
 * blocks refuse as `readDeltaBlock` states, its sections refuse as `readRotarySections` states, or
 * its flags disagree with the interval. A `qwen35` file's `rope.dimension_sections` gives `sections`,
 * which is absent where the file holds no such key.
 *
 * @param metadata - The base file's metadata
 * @returns The decoder's shape
 *
 * @example
 * ```ts
 * readArchitecture(header.metadata).layers // 30
 * ```
 */
export function readArchitecture(metadata: ReadonlyMap<string, GGUFValue>): Architecture {
	const family = readFamily(metadata)
	const dimension = readArchitectureInteger(metadata, family, 'dimension')
	const blocks = readArchitectureInteger(metadata, family, 'layers')
	const predictors =
		family === 'llama'
			? 0
			: (readMetadataInteger(metadata, renderArchitectureKey(family, 'predictors')) ?? 0)
	const layers = blocks - predictors
	const queries = readArchitectureInteger(metadata, family, 'queries')
	const groups = readMetadataInteger(metadata, renderArchitectureKey(family, 'groups')) ?? queries
	const width = readArchitectureInteger(metadata, family, 'width')
	const vocabulary = requireMetadata(
		readMetadataInteger(metadata, renderArchitectureKey(family, 'vocabulary')) ??
			readMetadataStrings(metadata, GGUF_KEYS.tokens)?.length,
		renderArchitectureKey(family, 'vocabulary'),
	)
	const theta = readMetadataNumber(metadata, renderArchitectureKey(family, 'theta')) ?? LLAMA_THETA
	const epsilon = requireMetadata(
		readMetadataNumber(metadata, renderArchitectureKey(family, 'epsilon')),
		renderArchitectureKey(family, 'epsilon'),
	)
	const head =
		family === 'llama' ? dimension / queries : readArchitectureInteger(metadata, family, 'head')
	const rotary = family === 'llama' ? head : readArchitectureInteger(metadata, family, 'rotary')
	const value = family === 'llama' ? head : readArchitectureInteger(metadata, family, 'value')
	const counts = [dimension, layers, queries, groups, head, rotary, width, vocabulary]
	if (
		!counts.every((count) => count > 0) ||
		predictors < 0 ||
		!Number.isInteger(head) ||
		queries % groups !== 0 ||
		rotary % 2 !== 0 ||
		rotary > head ||
		value !== head ||
		!(theta > 0) ||
		!(epsilon > 0) ||
		!Number.isFinite(theta) ||
		!Number.isFinite(epsilon)
	) {
		throw new InferError(
			family === 'llama'
				? 'The llama metadata describes no decoder the runtime reads: each count is positive, the query heads divide the width into an even head size, the key-value heads divide the query heads, and theta and epsilon are positive and finite.'
				: `The ${family} metadata describes no decoder the runtime reads: each count is positive, the prediction blocks leave a decoder block, the key-value heads divide the query heads, the value heads are as wide as the key heads, an even rotary width fits the head, and theta and epsilon are positive and finite.`,
			{
				code: 'FORMAT',
				context: {
					dimension,
					layers,
					queries,
					groups,
					head,
					value,
					rotary,
					width,
					vocabulary,
					theta,
					epsilon,
				},
			},
		)
	}
	const shape = {
		family,
		dimension,
		layers,
		queries,
		groups,
		head,
		rotary,
		width,
		vocabulary,
		theta,
		epsilon,
	}
	if (family === 'llama') return shape
	const sections = readRotarySections(metadata, family, rotary)
	const architecture: Architecture = {
		...shape,
		delta: readDeltaBlock(metadata, width),
		...(sections === undefined ? {} : { sections }),
	}
	const key = renderArchitectureKey(family, 'recurrent')
	const flags = readMetadataBooleans(metadata, key)
	if (flags === undefined) return architecture
	// The file bounds its flags and not its count, so the mixers are built only where the two agree.
	const agrees =
		flags.length === blocks &&
		computeMixers(architecture).every((mixer, layer) => flags[layer] === (mixer === 'delta')) &&
		!flags.slice(layers).includes(true)
	if (!agrees) {
		throw new InferError(
			`The ${quoteFaultText(key)} metadata key disagrees with the ${quoteFaultText(
				renderArchitectureKey(family, 'interval'),
			)} key over ${blocks} blocks; the runtime reads a delta block wherever the interval places no attention block.`,
			{ code: 'FORMAT', context: { key, blocks, flags: flags.length } },
		)
	}
	return architecture
}

/**
 * Computes the mixer each block of a decoder runs, in layer order.
 *
 * @remarks
 * Block `i` runs attention where the architecture has no delta blocks or their `interval` divides
 * `i + 1`, and the gated delta rule otherwise.
 *
 * @example
 * ```ts
 * computeMixers(architecture).slice(0, 4) // ['delta', 'delta', 'delta', 'attention'], at an interval of 4
 * ```
 */
export function computeMixers(architecture: Architecture): readonly BlockMixer[] {
	const { layers, delta } = architecture
	return Array.from({ length: layers }, (_, layer) =>
		delta === undefined || (layer + 1) % delta.interval === 0 ? 'attention' : 'delta',
	)
}

/**
 * Nests dotted-path entries into a record tree: each path's first segment keys a member, and the
 * remaining segments key members below it.
 *
 * @remarks
 * Thrown with the `RECORD` code when one path ends where another continues, so a key is both a
 * value and a record.
 *
 * @param entries - Each path, as segments, with its value
 * @returns The record tree
 *
 * @example
 * ```ts
 * nestEntries([[['calibration', 'temperature'], 1.4]]) // { calibration: { temperature: 1.4 } }
 * ```
 */
export function nestEntries(
	entries: ReadonlyArray<readonly [path: readonly string[], value: unknown]>,
): Readonly<Record<string, unknown>> {
	const names = [...new Set(entries.map(([path]) => path[0] ?? ''))]
	return Object.fromEntries(
		names.map((name) => {
			const group = entries.filter(([path]) => (path[0] ?? '') === name)
			const leaf = group.find(([path]) => path.length <= 1)
			if (leaf !== undefined && group.length > 1) {
				throw new InferError(
					`The head record key ${quoteFaultText(name)} holds a value and further keys below it.`,
					{ code: 'RECORD', context: { key: name } },
				)
			}
			return [
				name,
				leaf === undefined
					? nestEntries(group.map(([path, value]) => [path.slice(1), value] as const))
					: leaf[1],
			]
		}),
	)
}

/**
 * Admits an owned head record whole against its contract and its cross-member invariants.
 *
 * @remarks
 * Thrown with the `RECORD` code when the value omits a member `HeadRecord` requires, carries one it
 * does not declare, holds a member of the wrong shape, holds a bias count other than its label
 * count, or repeats a label. The context carries the contract's faults.
 *
 * @param value - The record to admit
 * @returns The admitted record
 *
 * @example
 * ```ts
 * admitHeadRecord({ ...record, color: 'red' }) // throws InferError { code: 'RECORD' }
 * ```
 */
export function admitHeadRecord(value: unknown): HeadRecord {
	const outcome = admitValue(headRecordContract, value)
	if (!outcome.success) {
		throw new InferError(
			`The head record fails its contract. ${describeFaults(outcome.error.faults, headRecordContract.schema)}`,
			{ code: 'RECORD', context: { faults: outcome.error.faults } },
		)
	}
	const record = outcome.value
	if (record.calibration.bias.length !== record.labels.length) {
		throw new InferError(
			`The head record holds ${record.labels.length} labels and ${record.calibration.bias.length} bias values; it holds one bias value per label.`,
			{
				code: 'RECORD',
				context: { labels: record.labels.length, bias: record.calibration.bias.length },
			},
		)
	}
	if (new Set(record.labels).size !== record.labels.length) {
		throw new InferError('The head record repeats a label; each label names one output.', {
			code: 'RECORD',
		})
	}
	return record
}

/**
 * Reads and admits a head file's owned `orkestrel.*` record from its metadata.
 *
 * @remarks
 * Every key under `HEAD_RECORD_PREFIX` is part of the record: its dotted remainder nests, so
 * `orkestrel.calibration.temperature` sets `calibration.temperature`, and each
 * `orkestrel.metrics.<name>` sets one metric. A record with no metric key reads an empty `metrics`.
 * The record is owned, so it is admitted whole: thrown with the `RECORD` code when the file carries
 * no record key, or as `admitHeadRecord` states.
 *
 * @param metadata - The head file's metadata
 * @returns The admitted record
 *
 * @example
 * ```ts
 * readHeadRecord(header.metadata).depth // 18
 * ```
 */
export function readHeadRecord(metadata: ReadonlyMap<string, GGUFValue>): HeadRecord {
	const entries = Array.from(metadata)
		.filter(([key]) => key.startsWith(HEAD_RECORD_PREFIX))
		.map(([key, value]) => [key.slice(HEAD_RECORD_PREFIX.length).split('.'), value.value] as const)
	if (entries.length === 0) {
		throw new InferError(`The file carries no ${HEAD_RECORD_PREFIX}* head record.`, {
			code: 'RECORD',
		})
	}
	return admitHeadRecord({ metrics: {}, ...nestEntries(entries) })
}

/**
 * Projects an owned head record into the `orkestrel.*` metadata a head file carries.
 *
 * @remarks
 * Digests, `pooling`, and labels store as strings, `depth` as a `uint32`, and the temperature, the
 * bias, the seed, and each metric as `float64`, which holds each exactly. Thrown with the `RECORD`
 * code when the record fails `admitHeadRecord`, or a metric name is empty or holds a dot.
 *
 * @param record - The record
 * @returns The metadata entries, in record order
 *
 * @example
 * ```ts
 * headRecordToMetadata(record).get('orkestrel.depth') // { encoding: 'uint32', value: 18 }
 * ```
 */
export function headRecordToMetadata(record: HeadRecord): ReadonlyMap<string, GGUFValue> {
	const admitted = admitHeadRecord(record)
	const metrics = Object.entries(admitted.metrics)
	const unnamed = metrics.find(([name]) => name.length === 0 || name.includes('.'))
	if (unnamed !== undefined) {
		throw new InferError(
			`The metric name ${quoteFaultText(unnamed[0])} is empty or holds a dot; a metric name is one key segment.`,
			{ code: 'RECORD', context: { metric: unnamed[0] } },
		)
	}
	return new Map<string, GGUFValue>([
		[`${HEAD_RECORD_PREFIX}base`, { encoding: 'string', value: admitted.base }],
		[`${HEAD_RECORD_PREFIX}depth`, { encoding: 'uint32', value: admitted.depth }],
		[`${HEAD_RECORD_PREFIX}pooling`, { encoding: 'string', value: admitted.pooling }],
		[`${HEAD_RECORD_PREFIX}signature`, { encoding: 'string', value: admitted.signature }],
		[
			`${HEAD_RECORD_PREFIX}labels`,
			{ encoding: 'array', element: 'string', value: admitted.labels },
		],
		[
			`${HEAD_RECORD_PREFIX}calibration.temperature`,
			{ encoding: 'float64', value: admitted.calibration.temperature },
		],
		[
			`${HEAD_RECORD_PREFIX}calibration.bias`,
			{ encoding: 'array', element: 'float64', value: admitted.calibration.bias },
		],
		[`${HEAD_RECORD_PREFIX}dataset`, { encoding: 'string', value: admitted.dataset }],
		[`${HEAD_RECORD_PREFIX}seed`, { encoding: 'float64', value: admitted.seed }],
		...metrics.map(([name, value]): readonly [string, GGUFValue] => [
			`${HEAD_RECORD_PREFIX}metrics.${name}`,
			{ encoding: 'float64', value },
		]),
	])
}

/**
 * Reads JSON text whose root is an object.
 *
 * @remarks
 * Thrown with the `FORMAT` code, naming `subject`, when the text is not JSON or its root is not an
 * object.
 *
 * @param text - The JSON text
 * @param subject - The name of the file or section the text comes from
 * @returns The root object
 *
 * @example
 * ```ts
 * readJSONRecord('{"vocab_size": 49152}', 'config.json') // { vocab_size: 49152 }
 * ```
 */
export function readJSONRecord(text: string, subject: string): Readonly<Record<string, unknown>> {
	const value = parseJSON(text)
	if (isRecord(value)) return value
	throw new InferError(`The ${subject} text is not a JSON object.`, {
		code: 'FORMAT',
		context: { subject },
	})
}

/**
 * Reads one member of a JSON object and checks it against a guard.
 *
 * @remarks
 * Thrown with the `FORMAT` code, naming the member's path, when the guard refuses the member.
 *
 * @param record - The JSON object
 * @param key - The member's key
 * @param guard - The check the member passes
 * @param subject - The path of the object, for the refusal
 * @returns The member
 *
 * @example
 * ```ts
 * readJSONMember(config, 'hidden_size', isNumber, 'config.json') // 576
 * ```
 */
export function readJSONMember<T>(
	record: Readonly<Record<string, unknown>>,
	key: string,
	guard: (value: unknown) => value is T,
	subject: string,
): T {
	const value = Object.hasOwn(record, key) ? record[key] : undefined
	if (guard(value)) return value
	throw new InferError(
		`The ${subject} member ${quoteFaultText(key)} holds ${quoteFaultText(String(JSON.stringify(value)))}, which the importer does not read.`,
		{ code: 'FORMAT', context: { subject, key } },
	)
}

/**
 * Checks one member of a JSON object against a predicate the importer requires it to meet.
 *
 * @remarks
 * Thrown with the `FORMAT` code, naming the member's path, when the predicate refuses the member.
 * An absent member reads as `undefined`.
 *
 * @param record - The JSON object
 * @param key - The member's key
 * @param predicate - The condition the member meets
 * @param subject - The path of the object, for the refusal
 *
 * @example
 * ```ts
 * checkJSONMember(config, 'model_type', (value) => value === 'llama', 'config.json')
 * ```
 */
export function checkJSONMember(
	record: Readonly<Record<string, unknown>>,
	key: string,
	predicate: (value: unknown) => boolean,
	subject: string,
): void {
	readJSONMember(record, key, (value): value is unknown => predicate(value), subject)
}

/**
 * Checks whether a byte value stands for itself in GPT-2's byte-level alphabet.
 *
 * @param byte - The byte value
 * @returns True if the byte is printable Latin-1 other than the soft hyphen; false otherwise
 *
 * @example
 * ```ts
 * matchesPrintable(65) // true
 * matchesPrintable(32) // false
 * ```
 */
export function matchesPrintable(byte: number): boolean {
	return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || (byte >= 174 && byte <= 255)
}

/**
 * Projects a Hugging Face Llama `config.json` into the `general.*`, `llama.*`, and special-token
 * metadata of a GGUF base file.
 *
 * @remarks
 * The configuration is foreign, so only what the projection reads is checked: `model_type` is
 * `llama`; `hidden_act`, when present, is `silu`; `rope_scaling`, `attention_bias`, and `mlp_bias`
 * are absent, null, or false; `head_dim`, when present, equals the width over the heads; and each
 * count is a positive integer. `num_key_value_heads` defaults to `num_attention_heads`, `rope_theta`
 * to `LLAMA_THETA`, and `max_position_embeddings` to `LLAMA_CONTEXT`. `bos_token_id` and
 * `eos_token_id` carry over when present. `rope_theta` and `rms_norm_eps` store as `float32`, as
 * llama.cpp stores them, rounded to the value a reader reads back. Thrown with the `FORMAT` code on
 * the first member it cannot read, or when the heads do not split the width into an even head size.
 *
 * @param config - The `config.json` text
 * @returns The metadata, in GGUF order
 *
 * @example
 * ```ts
 * configToMetadata(text).get('llama.block_count') // { encoding: 'uint32', value: 30 }
 * ```
 */
export function configToMetadata(config: string): ReadonlyMap<string, GGUFValue> {
	const json = readJSONRecord(config, 'config.json')
	checkJSONMember(json, 'model_type', (value) => value === 'llama', 'config.json')
	checkJSONMember(
		json,
		'hidden_act',
		(value) => isUndefined(value) || value === 'silu',
		'config.json',
	)
	checkJSONMember(json, 'rope_scaling', isAbsent, 'config.json')
	checkJSONMember(
		json,
		'attention_bias',
		(value) => isAbsent(value) || value === false,
		'config.json',
	)
	checkJSONMember(json, 'mlp_bias', (value) => isAbsent(value) || value === false, 'config.json')
	const dimension = readJSONMember(json, 'hidden_size', isPositiveInteger, 'config.json')
	const layers = readJSONMember(json, 'num_hidden_layers', isPositiveInteger, 'config.json')
	const queries = readJSONMember(json, 'num_attention_heads', isPositiveInteger, 'config.json')
	const groups = Object.hasOwn(json, 'num_key_value_heads')
		? readJSONMember(json, 'num_key_value_heads', isPositiveInteger, 'config.json')
		: queries
	const width = readJSONMember(json, 'intermediate_size', isPositiveInteger, 'config.json')
	const vocabulary = readJSONMember(json, 'vocab_size', isPositiveInteger, 'config.json')
	const theta = Object.hasOwn(json, 'rope_theta')
		? readJSONMember(json, 'rope_theta', isPositiveNumber, 'config.json')
		: LLAMA_THETA
	const epsilon = readJSONMember(json, 'rms_norm_eps', isPositiveNumber, 'config.json')
	const context = Object.hasOwn(json, 'max_position_embeddings')
		? readJSONMember(json, 'max_position_embeddings', isPositiveInteger, 'config.json')
		: LLAMA_CONTEXT
	const head = dimension / queries
	if (!Number.isInteger(head) || head % 2 !== 0 || queries % groups !== 0) {
		throw new InferError(
			`The config.json heads do not split the ${dimension}-wide stream: ${queries} query heads give a head size of ${head}, which is not an even integer, or ${groups} key-value heads do not divide them.`,
			{ code: 'FORMAT', context: { subject: 'config.json', dimension, queries, groups } },
		)
	}
	checkJSONMember(json, 'head_dim', (value) => isUndefined(value) || value === head, 'config.json')
	const specials = (['bos_token_id', 'eos_token_id'] as const)
		.filter((key) => Object.hasOwn(json, key))
		.map((key): readonly [string, GGUFValue] => [
			key === 'bos_token_id' ? GGUF_KEYS.begin : GGUF_KEYS.end,
			{ encoding: 'uint32', value: readJSONMember(json, key, isNonNegativeInteger, 'config.json') },
		])
	return new Map<string, GGUFValue>([
		[GGUF_KEYS.architecture, { encoding: 'string', value: 'llama' }],
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
		[renderArchitectureKey('llama', 'context'), { encoding: 'uint32', value: context }],
		[renderArchitectureKey('llama', 'dimension'), { encoding: 'uint32', value: dimension }],
		[renderArchitectureKey('llama', 'layers'), { encoding: 'uint32', value: layers }],
		[renderArchitectureKey('llama', 'width'), { encoding: 'uint32', value: width }],
		[renderArchitectureKey('llama', 'queries'), { encoding: 'uint32', value: queries }],
		[renderArchitectureKey('llama', 'groups'), { encoding: 'uint32', value: groups }],
		[renderArchitectureKey('llama', 'theta'), { encoding: 'float32', value: Math.fround(theta) }],
		[
			renderArchitectureKey('llama', 'epsilon'),
			{ encoding: 'float32', value: Math.fround(epsilon) },
		],
		[renderArchitectureKey('llama', 'rotary'), { encoding: 'uint32', value: head }],
		[renderArchitectureKey('llama', 'vocabulary'), { encoding: 'uint32', value: vocabulary }],
		...specials,
	])
}

/**
 * Reads the pre-tokenizer a `tokenizer.json` declares and names the `tokenizer.ggml.pre` value
 * llama.cpp gives it.
 *
 * @remarks
 * Reads `smollm` for a sequence of `Digits` with `individual_digits` and then `ByteLevel`, and
 * `gpt-2` for `ByteLevel` alone, where `ByteLevel` adds no prefix space and applies its pattern.
 * Thrown with the `FORMAT` code for any other pre-tokenizer.
 *
 * @param json - The parsed `tokenizer.json`
 * @returns The `tokenizer.ggml.pre` value
 *
 * @example
 * ```ts
 * readTokenizerPre(json) // 'smollm'
 * ```
 */
export function readTokenizerPre(json: Readonly<Record<string, unknown>>): string {
	const pre = readJSONMember(json, 'pre_tokenizer', isRecord, 'tokenizer.json')
	const steps =
		pre['type'] === 'Sequence'
			? readJSONMember(pre, 'pretokenizers', isArray, 'tokenizer.json pre_tokenizer')
			: [pre]
	const [first, second] = steps
	const level = steps.length === 2 ? second : first
	const digits =
		steps.length === 2 &&
		isRecord(first) &&
		first['type'] === 'Digits' &&
		first['individual_digits'] === true
	if (
		steps.length <= 2 &&
		(steps.length === 1 || digits) &&
		isRecord(level) &&
		level['type'] === 'ByteLevel' &&
		level['add_prefix_space'] === false &&
		(level['use_regex'] ?? true) === true
	) {
		return digits ? 'smollm' : 'gpt-2'
	}
	throw new InferError(
		'The tokenizer.json pre-tokenizer is neither ByteLevel nor Digits then ByteLevel, with no prefix space; the importer reads those two.',
		{ code: 'FORMAT', context: { subject: 'tokenizer.json', key: 'pre_tokenizer' } },
	)
}

/**
 * Reads a BPE merge list in either the `"a b"` string form or the `["a", "b"]` pair form.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the list or a merge has neither form.
 *
 * @param value - The `model.merges` member of a `tokenizer.json`
 * @returns The merges, each as `"a b"`, in rank order
 *
 * @example
 * ```ts
 * readMerges([['Ġ', 't'], 'h e']) // ['Ġ t', 'h e']
 * ```
 */
export function readMerges(value: unknown): readonly string[] {
	if (!isArray(value)) {
		throw new InferError('The tokenizer.json model.merges member is not a list.', {
			code: 'FORMAT',
			context: { key: 'merges' },
		})
	}
	return value.map((merge, index) => {
		if (isString(merge) && merge.split(' ').length === 2) return merge
		if (isArray(merge) && merge.length === 2 && merge.every((part) => isString(part))) {
			return merge.join(' ')
		}
		throw new InferError(
			`The tokenizer.json merge at index ${index} is neither "a b" nor ["a", "b"].`,
			{ code: 'FORMAT', context: { key: 'merges', index } },
		)
	})
}

/**
 * Projects a byte-level BPE `tokenizer.json`, and the `tokenizer_config.json` beside it when given,
 * into the `tokenizer.*` metadata of a GGUF base file.
 *
 * @remarks
 * The definition is foreign, so only what the projection reads is checked: no normalizer; a
 * pre-tokenizer `readTokenizerPre` reads; no post-processor, or a `ByteLevel` one; a `ByteLevel`
 * decoder; and a `BPE` model with no dropout, unknown token, affixes, or byte fallback. Every token
 * id from 0 up is present once across the vocabulary and the added tokens, and an added token neither
 * strips nor matches single words. A special added token stores as `control` and any other added
 * token as `defined`.
 *
 * The configuration is read as llama.cpp's converter reads it. Each of `bos_token`, `eos_token`,
 * `eot_token`, and `eom_token`, a string or an object whose `content` is a string, names the first
 * added token with that text, and its id stores under `begin`, `end`, `turn`, or `message` of
 * `GGUF_KEYS`; a text no added token carries stores nothing. `chat_template`, a string, stores under
 * `tokenizer.chat_template`. `tokenizer.ggml.add_bos_token` stores the `add_bos_token` member when
 * the post-processor is null, and `false` when that member is absent, when no configuration is
 * given, or when a `ByteLevel` post-processor adds no token. Each of those members may be absent or
 * null. Thrown with the `FORMAT` code on the first member it cannot read.
 *
 * @param tokenizer - The `tokenizer.json` text
 * @param settings - The `tokenizer_config.json` text, when the checkpoint holds one
 * @returns The metadata, in GGUF order
 *
 * @example
 * ```ts
 * tokenizerToMetadata(text).get('tokenizer.ggml.model') // { encoding: 'string', value: 'gpt2' }
 * ```
 */
export function tokenizerToMetadata(
	tokenizer: string,
	settings?: string,
): ReadonlyMap<string, GGUFValue> {
	const json = readJSONRecord(tokenizer, 'tokenizer.json')
	checkJSONMember(json, 'normalizer', isNull, 'tokenizer.json')
	checkJSONMember(
		json,
		'post_processor',
		(value) => isNull(value) || (isRecord(value) && value['type'] === 'ByteLevel'),
		'tokenizer.json',
	)
	checkJSONMember(
		json,
		'decoder',
		(value) => isRecord(value) && value['type'] === 'ByteLevel',
		'tokenizer.json',
	)
	const pre = readTokenizerPre(json)
	const model = readJSONMember(json, 'model', isRecord, 'tokenizer.json')
	const subject = 'tokenizer.json model'
	checkJSONMember(model, 'type', (value) => value === 'BPE', subject)
	checkJSONMember(model, 'dropout', isAbsent, subject)
	checkJSONMember(model, 'unk_token', isAbsent, subject)
	checkJSONMember(
		model,
		'continuing_subword_prefix',
		(value) => isAbsent(value) || value === '',
		subject,
	)
	checkJSONMember(model, 'end_of_word_suffix', (value) => isAbsent(value) || value === '', subject)
	checkJSONMember(model, 'byte_fallback', (value) => isAbsent(value) || value === false, subject)
	checkJSONMember(model, 'ignore_merges', (value) => isAbsent(value) || value === false, subject)
	const vocab = readJSONMember(model, 'vocab', isRecord, subject)
	const added = readJSONMember(json, 'added_tokens', isArray, 'tokenizer.json')
	const listed = Object.entries(vocab).map(([token, id]): readonly [number, string, number] => {
		if (!isNonNegativeInteger(id)) {
			throw new InferError(
				`The tokenizer.json vocabulary entry ${quoteFaultText(token)} has no non-negative integer id.`,
				{ code: 'FORMAT', context: { token } },
			)
		}
		return [id, token, TOKEN_TYPES.normal]
	})
	const extra = added.map((entry, index): readonly [number, string, number] => {
		const path = `tokenizer.json added_tokens[${index}]`
		if (!isRecord(entry)) {
			throw new InferError(`The ${path} entry is not an object.`, {
				code: 'FORMAT',
				context: { subject: path },
			})
		}
		const id = readJSONMember(entry, 'id', isNonNegativeInteger, path)
		const content = readJSONMember(entry, 'content', isString, path)
		const special = readJSONMember(entry, 'special', isBoolean, path)
		checkJSONMember(entry, 'lstrip', (value) => isAbsent(value) || value === false, path)
		checkJSONMember(entry, 'rstrip', (value) => isAbsent(value) || value === false, path)
		checkJSONMember(entry, 'single_word', (value) => isAbsent(value) || value === false, path)
		return [id, content, special ? TOKEN_TYPES.control : TOKEN_TYPES.defined]
	})
	const byId = new Map<number, readonly [number, string, number]>([
		...listed.map((entry) => [entry[0], entry] as const),
		...extra.map((entry) => [entry[0], entry] as const),
	])
	const clash = [...listed, ...extra].find(([id, token]) => byId.get(id)?.[1] !== token)
	if (clash !== undefined) {
		throw new InferError(`The tokenizer.json gives id ${clash[0]} to two different tokens.`, {
			code: 'FORMAT',
			context: { id: clash[0] },
		})
	}
	const entries = Array.from({ length: byId.size }, (_, id) => byId.get(id))
	const gap = entries.findIndex((entry) => entry === undefined)
	if (gap !== -1) {
		throw new InferError(
			`The tokenizer.json token ids are not dense: id ${gap} is missing below the ${byId.size} ids it holds.`,
			{ code: 'FORMAT', context: { id: gap } },
		)
	}
	const tokens = entries.map((entry) => entry?.[1] ?? '')
	const types = entries.map((entry) => entry?.[2] ?? TOKEN_TYPES.normal)
	if (new Set(tokens).size !== tokens.length) {
		throw new InferError('The tokenizer.json gives one token two ids.', { code: 'FORMAT' })
	}
	const merges = readMerges(model['merges'])
	const config = settings === undefined ? {} : readJSONRecord(settings, 'tokenizer_config.json')
	const specials = (
		[
			['bos_token', GGUF_KEYS.begin],
			['eos_token', GGUF_KEYS.end],
			['eot_token', GGUF_KEYS.turn],
			['eom_token', GGUF_KEYS.message],
		] as const
	).flatMap(([key, target]): ReadonlyArray<readonly [string, GGUFValue]> => {
		const entry = readJSONMember(
			config,
			key,
			(value): value is string | Readonly<Record<string, unknown>> | null | undefined =>
				isAbsent(value) || isString(value) || (isRecord(value) && isString(value['content'])),
			'tokenizer_config.json',
		)
		const content = isRecord(entry) ? entry['content'] : entry
		const id = extra.find(([, text]) => text === content)?.[0]
		return id === undefined ? [] : [[target, { encoding: 'uint32', value: id }]]
	})
	const template = readJSONMember(
		config,
		'chat_template',
		(value): value is string | null | undefined => isAbsent(value) || isString(value),
		'tokenizer_config.json',
	)
	const prepend = readJSONMember(
		config,
		'add_bos_token',
		(value): value is boolean | null | undefined => isAbsent(value) || isBoolean(value),
		'tokenizer_config.json',
	)
	return new Map<string, GGUFValue>([
		[GGUF_KEYS.model, { encoding: 'string', value: 'gpt2' }],
		[GGUF_KEYS.pre, { encoding: 'string', value: pre }],
		[GGUF_KEYS.tokens, { encoding: 'array', element: 'string', value: tokens }],
		[GGUF_KEYS.types, { encoding: 'array', element: 'int32', value: types }],
		[GGUF_KEYS.merges, { encoding: 'array', element: 'string', value: merges }],
		...specials,
		[
			GGUF_KEYS.prepend,
			{ encoding: 'bool', value: prepend === true && isNull(json['post_processor']) },
		],
		...(isString(template)
			? [[GGUF_KEYS.template, { encoding: 'string', value: template }] as const]
			: []),
	])
}

/**
 * Reads a safetensors file's header into tensor records of the formats the runtime reads.
 *
 * @remarks
 * Each record keeps its safetensors name, lists its extents innermost first as GGUF does, and holds
 * its offset from the start of the data section, which begins at the returned offset. Thrown with
 * the `FORMAT` code for a header length past the file or `SAFETENSORS_HEADER_LIMIT`, a header that
 * is not a UTF-8 JSON object, a dtype outside `SAFETENSORS_FORMATS` (F32, F16, and BF16), an entry whose offsets fall
 * outside the data section or disagree with its shape, or two entries whose data overlap.
 *
 * @param bytes - The safetensors file
 * @returns The tensor records, in header order, and the byte the data section starts at
 *
 * @example
 * ```ts
 * const [tensors, start] = readSafetensors(bytes)
 * tensors.find((tensor) => tensor.name === 'model.norm.weight')?.dimensions // [576]
 * ```
 */
export function readSafetensors(
	bytes: Uint8Array,
): readonly [tensors: readonly SafetensorsTensor[], offset: number] {
	if (bytes.length < 8) {
		throw new InferError(
			`The safetensors file holds ${bytes.length} bytes, fewer than its 8-byte header length.`,
			{ code: 'FORMAT', context: { size: bytes.length } },
		)
	}
	const length = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getBigUint64(
		0,
		true,
	)
	if (length > BigInt(Math.min(SAFETENSORS_HEADER_LIMIT, bytes.length - 8))) {
		throw new InferError(
			`The safetensors header declares ${length} bytes, past the file or the ${SAFETENSORS_HEADER_LIMIT}-byte limit.`,
			{ code: 'FORMAT', context: { length: String(length) } },
		)
	}
	const start = 8 + Number(length)
	const text = decodeUTF8(bytes.subarray(8, start))
	if (text === undefined) {
		throw new InferError('The safetensors header is not well-formed UTF-8.', { code: 'FORMAT' })
	}
	const json = readJSONRecord(text, 'safetensors header')
	const available = bytes.length - start
	const tensors = Object.entries(json)
		.filter(([name]) => name !== '__metadata__')
		.map(([name, entry]) => readSafetensorsEntry(name, entry, available))
	const overlap = findTensorOverlap(tensors)
	if (overlap !== undefined) {
		throw new InferError(
			`The safetensors entry ${quoteFaultText(overlap.name)} overlaps the entry before it.`,
			{ code: 'FORMAT', context: { name: overlap.name } },
		)
	}
	return [tensors, start]
}

/**
 * Reads one safetensors header entry into a tensor record.
 *
 * @remarks
 * Thrown with the `FORMAT` code as `readSafetensors` states: the `dtype` is one of the
 * `SAFETENSORS_FORMATS`, so a compressed GGUF format name such as `Q8_0` refuses.
 *
 * @param name - The entry's name
 * @param entry - The entry's parsed value
 * @param available - The data section's length in bytes
 * @returns The record, with GGUF-ordered extents and a data-section offset
 *
 * @example
 * ```ts
 * readSafetensorsEntry('w', { dtype: 'BF16', shape: [2, 3], data_offsets: [0, 12] }, 12).dimensions // [3, 2]
 * ```
 */
export function readSafetensorsEntry(
	name: string,
	entry: unknown,
	available: number,
): SafetensorsTensor {
	const subject = `safetensors entry ${quoteFaultText(name)}`
	if (!isRecord(entry)) {
		throw new InferError(`The ${subject} is not an object.`, { code: 'FORMAT', context: { name } })
	}
	const format = readJSONMember(entry, 'dtype', literalOf(SAFETENSORS_FORMATS), subject)
	const shape = readJSONMember(entry, 'shape', isIntegerList, subject)
	const [first, last] = readJSONMember(
		entry,
		'data_offsets',
		(value): value is readonly number[] => isIntegerList(value) && value.length === 2,
		subject,
	)
	const begin = first ?? 0
	const end = last ?? 0
	const expected = computeElements(shape) * GGUF_BLOCKS[format].bytes
	if (begin > end || end > available || end - begin !== expected) {
		throw new InferError(
			`The ${subject} spans data bytes ${begin} to ${end}; its ${format} shape [${shape.join(', ')}] needs ${expected} bytes within the ${available}-byte data section.`,
			{ code: 'FORMAT', context: { name, begin, end, available } },
		)
	}
	return { name, dimensions: shape.toReversed(), format, offset: begin }
}

/**
 * Reads every tensor of one safetensors checkpoint file, with a view of its data.
 *
 * @remarks
 * Reads any architecture's tensors under their checkpoint names, in header order. Each tensor's
 * `bytes` views `weights` without a copy. Thrown with the `FORMAT` code as `readSafetensors` states.
 *
 * @param weights - The safetensors file, such as `model.safetensors`
 * @returns The tensors, in header order
 *
 * @example
 * ```ts
 * readCheckpoint(weights).find((tensor) => tensor.name === 'model.norm.weight')?.bytes.length // 1152
 * ```
 */
export function readCheckpoint(weights: Uint8Array): readonly CheckpointTensor[] {
	const [tensors, start] = readSafetensors(weights)
	return tensors.map((tensor) => ({
		name: tensor.name,
		dimensions: tensor.dimensions,
		format: tensor.format,
		bytes: weights.subarray(
			start + tensor.offset,
			start + tensor.offset + computeTensorBytes(tensor),
		),
	}))
}

/**
 * Reads every tensor of a sharded safetensors checkpoint through its `model.safetensors.index.json`.
 *
 * @remarks
 * Reads any architecture's tensors under their checkpoint names: the shards in the order the index
 * first names them, and each shard's tensors in header order. The index is foreign, so only its
 * `weight_map` member is read, an object that maps each tensor name to its shard's file name; an
 * index naming one shard is read like any other. Thrown with the `ARGUMENT` code when the index names
 * a shard `shards` lacks, or `shards` holds a file the index names for no tensor. Thrown with the
 * `FORMAT` code, naming the shard and the tensor, when the index is not a JSON object with a
 * `weight_map` of file names, a shard is not a safetensors file `readSafetensors` reads, a tensor is
 * stored in two shards, a shard holds a tensor the index does not list or maps to another shard, or
 * the index maps a tensor to a shard that does not hold it.
 *
 * @param index - The `model.safetensors.index.json` text
 * @param shards - Each shard's bytes, by the file name the index gives it
 * @returns The tensors, each viewing its shard's bytes
 *
 * @example
 * ```ts
 * const tensors = readShards(indexText, new Map([
 * 	['model-00001-of-00002.safetensors', first],
 * 	['model-00002-of-00002.safetensors', second],
 * ]))
 * ```
 */
export function readShards(
	index: string,
	shards: ReadonlyMap<string, Uint8Array>,
): readonly CheckpointTensor[] {
	const json = readJSONRecord(index, SAFETENSORS_INDEX)
	const map = readJSONMember(json, 'weight_map', isRecord, SAFETENSORS_INDEX)
	const mapped = new Map(
		Object.entries(map).map(([name, shard]): readonly [string, string] => {
			if (isString(shard)) return [name, shard]
			throw new InferError(
				`The ${SAFETENSORS_INDEX} weight_map maps the tensor ${quoteFaultText(name)} to ${quoteFaultText(String(JSON.stringify(shard)))}, which is not a shard file name.`,
				{ code: 'FORMAT', context: { subject: SAFETENSORS_INDEX, name } },
			)
		}),
	)
	const named = [...new Set(mapped.values())]
	const absent = named.find((shard) => !shards.has(shard))
	if (absent !== undefined) {
		throw new InferError(
			`The ${SAFETENSORS_INDEX} names the shard ${quoteFaultText(absent)}, which the call does not supply; it supplies ${[...shards.keys()].map((shard) => quoteFaultText(shard)).join(', ') || 'none'}.`,
			{ code: 'ARGUMENT', context: { shard: absent } },
		)
	}
	const unnamed = [...shards.keys()].find((shard) => !named.includes(shard))
	if (unnamed !== undefined) {
		throw new InferError(
			`The call supplies the shard ${quoteFaultText(unnamed)}, which the ${SAFETENSORS_INDEX} names for no tensor.`,
			{ code: 'ARGUMENT', context: { shard: unnamed } },
		)
	}
	const stored = named.flatMap((shard) => {
		try {
			return readCheckpoint(shards.get(shard) ?? new Uint8Array(0)).map(
				(tensor) => [shard, tensor] as const,
			)
		} catch (error) {
			if (!isInferError(error)) throw error
			throw new InferError(`The shard ${quoteFaultText(shard)} is unreadable: ${error.message}`, {
				code: error.code,
				context: { ...error.context, shard },
				cause: error,
			})
		}
	})
	const holders = new Map(stored.map(([shard, tensor]) => [tensor.name, shard]))
	const twice = stored.find(([shard, tensor]) => holders.get(tensor.name) !== shard)
	if (twice !== undefined) {
		const [shard, { name }] = twice
		const other = holders.get(name) ?? ''
		throw new InferError(
			`The tensor ${quoteFaultText(name)} is stored in both the shard ${quoteFaultText(shard)} and the shard ${quoteFaultText(other)}.`,
			{ code: 'FORMAT', context: { name, shards: [shard, other] } },
		)
	}
	const unlisted = stored.find(([, tensor]) => !mapped.has(tensor.name))
	if (unlisted !== undefined) {
		const [shard, { name }] = unlisted
		throw new InferError(
			`The shard ${quoteFaultText(shard)} holds the tensor ${quoteFaultText(name)}, which the ${SAFETENSORS_INDEX} does not list.`,
			{ code: 'FORMAT', context: { name, shard } },
		)
	}
	const misplaced = stored.find(([shard, tensor]) => mapped.get(tensor.name) !== shard)
	if (misplaced !== undefined) {
		const [shard, { name }] = misplaced
		throw new InferError(
			`The shard ${quoteFaultText(shard)} holds the tensor ${quoteFaultText(name)}, which the ${SAFETENSORS_INDEX} maps to the shard ${quoteFaultText(mapped.get(name) ?? '')}.`,
			{ code: 'FORMAT', context: { name, shard } },
		)
	}
	const missing = [...mapped].find(([name]) => !holders.has(name))
	if (missing !== undefined) {
		const [name, shard] = missing
		throw new InferError(
			`The ${SAFETENSORS_INDEX} maps the tensor ${quoteFaultText(name)} to the shard ${quoteFaultText(shard)}, which does not hold it.`,
			{ code: 'FORMAT', context: { name, shard } },
		)
	}
	return stored.map(([, tensor]) => tensor)
}

/**
 * Drops the checkpoint tensors whose name matches any of the patterns, keeping the rest in order.
 *
 * @remarks
 * Reads any architecture's names: an importer passes the patterns of the tensors its architecture
 * stores and its forward does not read, such as `LLAMA_BOOKKEEPING`. Each pattern is matched with
 * `String.prototype.search`, so a `g` or `y` flag carries no state between names.
 *
 * @param tensors - The checkpoint's tensors
 * @param patterns - The patterns of the names to drop
 * @returns The tensors no pattern matches
 *
 * @example
 * ```ts
 * dropTensors(tensors, LLAMA_BOOKKEEPING).some((tensor) => tensor.name.endsWith('inv_freq')) // false
 * ```
 */
export function dropTensors(
	tensors: readonly CheckpointTensor[],
	patterns: readonly RegExp[],
): readonly CheckpointTensor[] {
	return tensors.filter((tensor) => !patterns.some((pattern) => tensor.name.search(pattern) !== -1))
}

/**
 * Checks whether two lists of numbers hold the same numbers in the same order: a tensor's extents,
 * its stored bytes, or its widened bit patterns.
 *
 * @remarks
 * It compares the lengths, then calls `one.every` and compares each element `one` visits with the
 * element of `two` at its index by `===`, so `-0` equals `0`, NaN equals nothing, and a hole in `one`
 * is skipped as `every` skips it.
 *
 * @param one - One list
 * @param two - The other list
 * @returns True if both lists have one length and equal numbers at every index; false otherwise
 *
 * @example
 * ```ts
 * matchesElements([576, 49152], [576, 49152]) // true
 * matchesElements(Uint8Array.of(1, 2), Uint8Array.of(1)) // false
 * ```
 */
export function matchesElements(
	one: readonly number[] | Uint8Array | Uint32Array,
	two: readonly number[] | Uint8Array | Uint32Array,
): boolean {
	return one.length === two.length && one.every((value, index) => value === two[index])
}

/**
 * Checks whether two checkpoint tensors hold the same values at the same extents.
 *
 * @remarks
 * Compares the stored bytes when the formats agree, and otherwise each value's 32-bit pattern after
 * `widenTensor`, so `-0` differs from `0` and a NaN matches only the same NaN. Thrown with the
 * `ARGUMENT` code, as `widenTensor` states, when the formats differ and a tensor's bytes are not a
 * whole number of elements.
 *
 * @param one - A tensor
 * @param two - Another tensor
 * @returns True if the extents and every value agree; false otherwise
 *
 * @example
 * ```ts
 * matchesTensor(output, embedding) // true when a saver wrote a tied output out in full
 * ```
 */
export function matchesTensor(one: CheckpointTensor, two: CheckpointTensor): boolean {
	if (!matchesElements(one.dimensions, two.dimensions)) return false
	if (one.format === two.format) return matchesElements(one.bytes, two.bytes)
	return matchesElements(
		new Uint32Array(widenTensor(one.bytes, one.format).buffer),
		new Uint32Array(widenTensor(two.bytes, two.format).buffer),
	)
}

/**
 * Computes the GGUF extents, innermost first, of one decoder tensor from its GGUF name suffix.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code for a suffix outside `LLAMA_TENSORS` and `BLOCK_TENSORS`, and for a
 * delta block's own suffix where the architecture has no delta blocks.
 *
 * @param suffix - The GGUF name, or for a block tensor the part after `blk.<n>.`
 * @param architecture - The decoder's shape
 * @returns The extents
 *
 * @example
 * ```ts
 * computeTensorDimensions('attn_k.weight', architecture) // [576, 192]
 * ```
 */
export function computeTensorDimensions(
	suffix: string,
	architecture: Architecture,
): readonly number[] {
	const { family, dimension, queries, groups, head, width, vocabulary, delta } = architecture
	const gated = ARCHITECTURE_FAMILIES[family].gated ? 2 : 1
	switch (suffix) {
		case 'token_embd.weight':
		case 'output.weight':
			return [dimension, vocabulary]
		case 'attn_norm.weight':
		case 'ffn_norm.weight':
		case 'post_attention_norm.weight':
		case 'output_norm.weight':
			return [dimension]
		case 'attn_q.weight':
			return [dimension, gated * queries * head]
		case 'attn_k.weight':
		case 'attn_v.weight':
			return [dimension, groups * head]
		case 'attn_q_norm.weight':
		case 'attn_k_norm.weight':
			return [head]
		case 'attn_output.weight':
			return [queries * head, dimension]
		case 'ffn_gate.weight':
		case 'ffn_up.weight':
			return [dimension, width]
		case 'ffn_down.weight':
			return [width, dimension]
		default:
			break
	}
	if (delta !== undefined) {
		switch (suffix) {
			case 'attn_qkv.weight':
				return [dimension, computeChannels(delta)]
			case 'attn_gate.weight':
				return [dimension, delta.values * delta.head]
			case 'ssm_beta.weight':
			case 'ssm_alpha.weight':
				return [dimension, delta.values]
			case 'ssm_conv1d.weight':
				return [delta.taps, computeChannels(delta)]
			case 'ssm_dt.bias':
			case 'ssm_a':
				return [delta.values]
			case 'ssm_norm.weight':
				return [delta.head]
			case 'ssm_out.weight':
				return [delta.values * delta.head, dimension]
			default:
				break
		}
	}
	throw new InferError(
		`No tensor of the decoder's shape has the GGUF suffix ${quoteFaultText(suffix)}.`,
		{ code: 'ARGUMENT', context: { suffix } },
	)
}

/**
 * Lists the tensors of a Hugging Face Llama checkpoint in GGUF order, each with its Hugging Face
 * name, its GGUF name, and its GGUF extents.
 *
 * @remarks
 * The order is the embedding, each block's tensors in `LLAMA_BLOCK_TENSORS` order, the final norm,
 * and, when the output projection is not tied to the embedding, the output projection.
 *
 * @param architecture - The decoder's shape
 * @param tied - If `true`, the output projection reuses the embedding and is not listed; if `false`,
 * it is listed last
 * @returns The tensors, in GGUF order
 *
 * @example
 * ```ts
 * listLlamaTensors(architecture, true).length // 2 + 9 per layer + 0
 * ```
 */
export function listLlamaTensors(
	architecture: Architecture,
	tied: boolean,
): ReadonlyArray<readonly [source: string, target: string, dimensions: readonly number[]]> {
	const blocks = Array.from({ length: architecture.layers }, (_, layer) =>
		Object.entries(LLAMA_BLOCK_TENSORS).map(
			([source, target]) =>
				[
					`model.layers.${layer}.${source}`,
					`blk.${layer}.${target}`,
					computeTensorDimensions(target, architecture),
				] as const,
		),
	).flat()
	const outer = Object.entries(LLAMA_TENSORS).map(
		([source, target]) => [source, target, computeTensorDimensions(target, architecture)] as const,
	)
	const [embedding, norm, output] = outer
	return [
		...(embedding === undefined ? [] : [embedding]),
		...blocks,
		...(norm === undefined ? [] : [norm]),
		...(tied || output === undefined ? [] : [output]),
	]
}

/**
 * Computes the number of tensors a decoder's base file holds at least, without listing them.
 *
 * @remarks
 * The count is the embedding, the `BLOCK_TENSORS` of each block's mixer, the final norm, and, when
 * the output projection is not tied to the embedding, the output projection: for a `llama` shape, the
 * tensors `listLlamaTensors` lists. A file holding fewer distinct tensors than the count for its
 * declared layers cannot hold those layers, so a reader can refuse it before it builds anything per
 * layer.
 *
 * @param architecture - The decoder's shape
 * @param tied - If `true`, the output projection reuses the embedding and is not counted; if
 * `false`, it is counted
 * @returns The tensor count
 *
 * @example
 * ```ts
 * computeTensorCount(architecture, true) // 272, the tensors of SmolLM2-135M's base
 * ```
 */
export function computeTensorCount(architecture: Architecture, tied: boolean): number {
	const { family, layers } = architecture
	const { attention, delta } = BLOCK_TENSORS[family]
	const deltas = computeDeltaCount(architecture, layers)
	return (
		Object.keys(LLAMA_TENSORS).length -
		(tied ? 1 : 0) +
		(layers - deltas) * Object.keys(attention).length +
		deltas * Object.keys(delta).length
	)
}

/**
 * Reorders a rotary projection's rows from the Hugging Face half-split layout to the interleaved
 * layout llama.cpp's GGUF files hold.
 *
 * @remarks
 * Mirrors the `permute` step the llama.cpp converter applies to `q_proj` and `k_proj`: within each
 * head of `head` rows, output row `2j + i` takes input row `i * head / 2 + j`, for `i` of 0 and 1.
 * A forward over the result rotates adjacent pairs of each head. Thrown with the `ARGUMENT` code
 * when the rows do not split into `heads` heads of an even size.
 *
 * @param bytes - The projection's data, row-major, one row per output feature
 * @param heads - The number of heads its rows split into
 * @param row - The bytes one row occupies
 * @returns A fresh array of the reordered rows
 *
 * @example
 * ```ts
 * interleaveRotary(Uint8Array.of(0, 1, 2, 3), 1, 1) // Uint8Array [0, 2, 1, 3]
 * ```
 */
export function interleaveRotary(
	bytes: Uint8Array,
	heads: number,
	row: number,
): Uint8Array<ArrayBuffer> {
	const rows = bytes.length / row
	const head = rows / heads
	if (!Number.isInteger(rows) || !Number.isInteger(head) || head % 2 !== 0) {
		throw new InferError(
			`A rotary projection of ${bytes.length} bytes in rows of ${row} does not split into ${heads} heads of an even size.`,
			{ code: 'ARGUMENT', context: { bytes: bytes.length, heads, row } },
		)
	}
	const half = head / 2
	const reordered = new Uint8Array(bytes.length)
	for (let index = 0; index < rows; index += 1) {
		const within = index % head
		const source = index - within + (within % 2) * half + Math.floor(within / 2)
		reordered.set(bytes.subarray(source * row, (source + 1) * row), index * row)
	}
	return reordered
}

/**
 * Imports the tensors of a Hugging Face Llama checkpoint into the bytes of a GGUF base file.
 *
 * @remarks
 * Takes the tensors `readCheckpoint` or `readShards` read, the tokenizer from `tokenizer.json` text
 * and, when given, `tokenizer_config.json` text, and the shape from `config.json` text, and writes
 * one GGUF file with the llama.cpp conventions: the metadata `configToMetadata` and
 * `tokenizerToMetadata` project, a special token id from `tokenizer_config.json` taking the place of
 * the one `config.json` gives; the tensors renamed as `LLAMA_TENSORS` and `LLAMA_BLOCK_TENSORS` map
 * them, each one-dimensional tensor widened to F32, as llama.cpp's converter writes the norm gains,
 * and every other tensor kept in its stored format; the query and key projections reordered by
 * `interleaveRotary`; and no output projection when `config.json` ties it to the embedding. Widening
 * F16 or BF16 to F32 keeps every value. It drops the tensors `LLAMA_BOOKKEEPING` matches.
 *
 * `tie_word_embeddings` absent reads `false`, the `LlamaConfig` default. A tied configuration whose
 * checkpoint also holds `lm_head.weight`, as some savers write it out in full, imports when that
 * tensor matches `model.embed_tokens.weight` by `matchesTensor` and drops it; one that differs
 * refuses. An untied configuration needs `lm_head.weight`.
 *
 * The runtime keeps every weight of an imported base resident as F32, since a checkpoint holds F32,
 * F16, and BF16 tensors only, in one 32-bit WebAssembly memory of at most `KERNEL_PAGES` pages of
 * `MEMORY_PAGE` bytes, 4 GiB, after the regions `computeMemoryLength` counts. So the import refuses a
 * model whose 1-token regions and 4 bytes per `computeWeightLength` weight need more: about 1.07
 * billion loaded weights, the untied output excluded.
 *
 * The first two checks read the configuration's `num_hidden_layers` without building anything per
 * layer. A checkpoint holding fewer tensors than `computeTensorCount` gives for that count
 * refuses first, naming the first tensor it lacks and the declared count, so a hostile layer count
 * costs no more than the checkpoint's own size. The memory check follows.
 *
 * Thrown with the `FORMAT` code when an input cannot be read, the checkpoint holds too few tensors
 * for the declared layers, the model exceeds that memory, the token count differs from
 * `vocab_size`, a special token id names no token, `add_bos_token` holds with no beginning-of-sequence
 * id, two tensors share a name, a tied output differs from the embedding, the checkpoint lacks a
 * tensor or holds one the importer does not map, or a tensor's shape differs from the one the
 * configuration implies; each refusal names the tensor or the key.
 *
 * @param tensors - The checkpoint's tensors
 * @param tokenizer - The `tokenizer.json` text
 * @param config - The `config.json` text
 * @param settings - The `tokenizer_config.json` text, when the checkpoint holds one
 * @returns The GGUF file's bytes
 *
 * @example
 * ```ts
 * const base = importTensors(readCheckpoint(weights), tokenizerText, configText, settingsText)
 * readArchitecture(readGGUFHeader(base).metadata).layers // 30
 * ```
 */
export function importTensors(
	tensors: readonly CheckpointTensor[],
	tokenizer: string,
	config: string,
	settings?: string,
): Uint8Array<ArrayBuffer> {
	const metadata = new Map([
		...configToMetadata(config),
		...tokenizerToMetadata(tokenizer, settings),
	])
	const architecture = readArchitecture(metadata)
	const kept = dropTensors(tensors, LLAMA_BOOKKEEPING)
	const count = computeTensorCount(architecture, true)
	if (kept.length < count) {
		// A tensor of the first `kept.length` layers is missing, so the list that finds it stops there
		// and grows with the checkpoint, never with the declared count.
		const held = new Set(kept.map((tensor) => tensor.name))
		const reach = listLlamaTensors(
			{ ...architecture, layers: Math.min(architecture.layers, kept.length) },
			true,
		)
		const name = reach.find(([source]) => !held.has(source))?.[0] ?? ''
		throw new InferError(
			`The checkpoint lacks the tensor ${quoteFaultText(name)}: the num_hidden_layers of ${architecture.layers} in config.json needs at least ${count} tensors, and the checkpoint holds ${kept.length}.`,
			{
				code: 'FORMAT',
				context: { name, layers: architecture.layers, needed: count, tensors: kept.length },
			},
		)
	}
	const needed = 4 * (computeMemoryLength(architecture, 1) + computeWeightLength(architecture))
	if (needed > KERNEL_PAGES * MEMORY_PAGE) {
		throw new InferError(
			`The config.json model needs ${needed} bytes of WebAssembly memory for a 1-token state; the runtime's 32-bit memory holds ${KERNEL_PAGES * MEMORY_PAGE}.`,
			{ code: 'FORMAT', context: { subject: 'config.json', bytes: needed } },
		)
	}
	const tokens = readMetadataStrings(metadata, GGUF_KEYS.tokens)?.length ?? 0
	if (tokens !== architecture.vocabulary) {
		throw new InferError(
			`The tokenizer holds ${tokens} tokens and config.json declares a vocab_size of ${architecture.vocabulary}; the importer reads them equal.`,
			{ code: 'FORMAT', context: { tokens, vocabulary: architecture.vocabulary } },
		)
	}
	const stray = [GGUF_KEYS.begin, GGUF_KEYS.end, GGUF_KEYS.turn, GGUF_KEYS.message].find(
		(key) => (readMetadataInteger(metadata, key) ?? 0) >= tokens,
	)
	if (stray !== undefined) {
		throw new InferError(
			`The special token id ${String(readMetadataInteger(metadata, stray))} for ${quoteFaultText(stray)} names no token of the ${tokens}-token vocabulary.`,
			{ code: 'FORMAT', context: { key: stray, tokens } },
		)
	}
	if (readMetadataBoolean(metadata, GGUF_KEYS.prepend) === true && !metadata.has(GGUF_KEYS.begin)) {
		throw new InferError(
			'The tokenizer_config.json sets add_bos_token, and neither it nor config.json names a beginning-of-sequence token to prepend.',
			{ code: 'FORMAT', context: { key: GGUF_KEYS.prepend } },
		)
	}
	const tie = readJSONMember(
		readJSONRecord(config, 'config.json'),
		'tie_word_embeddings',
		(value): value is boolean | undefined => isUndefined(value) || isBoolean(value),
		'config.json',
	)
	const tied = tie === true
	const named = new Map(kept.map((tensor) => [tensor.name, tensor]))
	const twice = kept.find(
		(tensor, index) => kept.findIndex((other) => other.name === tensor.name) !== index,
	)
	if (twice !== undefined) {
		throw new InferError(`The checkpoint holds two tensors named ${quoteFaultText(twice.name)}.`, {
			code: 'FORMAT',
			context: { name: twice.name },
		})
	}
	const output = named.get('lm_head.weight')
	const embedding = named.get('model.embed_tokens.weight')
	if (
		tied &&
		output !== undefined &&
		embedding !== undefined &&
		!matchesTensor(output, embedding)
	) {
		throw new InferError(
			'The config.json ties the output to the embedding, and the checkpoint\'s "lm_head.weight" holds other values than its "model.embed_tokens.weight".',
			{ code: 'FORMAT', context: { name: 'lm_head.weight' } },
		)
	}
	const plan = listLlamaTensors(architecture, tied)
	const planned = new Set(plan.map(([source]) => source))
	const unmapped = kept.find(
		(tensor) => !planned.has(tensor.name) && !(tied && tensor.name === 'lm_head.weight'),
	)
	if (unmapped !== undefined) {
		throw new InferError(
			`The checkpoint holds the tensor ${quoteFaultText(unmapped.name)}, which no Llama GGUF tensor maps.`,
			{ code: 'FORMAT', context: { name: unmapped.name } },
		)
	}
	const pairs = plan.map(([source, target, dimensions]) => {
		const tensor = named.get(source)
		if (tensor === undefined) {
			throw new InferError(
				source === 'lm_head.weight'
					? 'The checkpoint lacks the tensor "lm_head.weight", which config.json needs, since its tie_word_embeddings is false or absent.'
					: `The checkpoint lacks the tensor ${quoteFaultText(source)}.`,
				{ code: 'FORMAT', context: { name: source } },
			)
		}
		if (
			!matchesElements(tensor.dimensions, dimensions) ||
			tensor.bytes.length !== computeElements(dimensions) * GGUF_BLOCKS[tensor.format].bytes
		) {
			throw new InferError(
				`The tensor ${quoteFaultText(source)} has extents [${tensor.dimensions.join(', ')}] in ${tensor.bytes.length} ${tensor.format} bytes; config.json implies [${dimensions.join(', ')}].`,
				{ code: 'FORMAT', context: { name: source } },
			)
		}
		const widened: CheckpointTensor =
			dimensions.length === 1 && tensor.format !== 'F32'
				? {
						...tensor,
						format: 'F32',
						bytes: encodeGGUFNumbers(
							'float32',
							Array.from(widenTensor(tensor.bytes, tensor.format)),
						),
					}
				: tensor
		return [widened, target] as const
	})
	const offsets: number[] = []
	let position = 0
	for (let index = 0; index < pairs.length; index += 1) {
		offsets.push(position)
		position = alignOffset(position + (pairs[index]?.[0].bytes.length ?? 0), GGUF_ALIGNMENT)
	}
	const data = new Uint8Array(position)
	const records = pairs.map(([tensor, target], index): GGUFTensor => {
		const offset = offsets[index] ?? 0
		const row = (tensor.dimensions[0] ?? 0) * GGUF_BLOCKS[tensor.format].bytes
		const heads = target.endsWith('.attn_q.weight')
			? architecture.queries
			: target.endsWith('.attn_k.weight')
				? architecture.groups
				: undefined
		data.set(
			heads === undefined ? tensor.bytes : interleaveRotary(tensor.bytes, heads, row),
			offset,
		)
		return { name: target, dimensions: tensor.dimensions, format: tensor.format, offset }
	})
	return buildGGUF(metadata, records, data)
}

/**
 * Imports a Hugging Face Llama base model saved as one safetensors file into the bytes of a GGUF
 * base file.
 *
 * @remarks
 * Reads the tensors with `readCheckpoint` and imports them as `importTensors` states, which owns
 * every refusal.
 *
 * @param weights - The `model.safetensors` bytes
 * @param tokenizer - The `tokenizer.json` text
 * @param config - The `config.json` text
 * @param settings - The `tokenizer_config.json` text, when the checkpoint holds one
 * @returns The GGUF file's bytes
 *
 * @example
 * ```ts
 * const base = importBase(weights, tokenizerText, configText)
 * readArchitecture(readGGUFHeader(base).metadata).layers // 30
 * ```
 */
export function importBase(
	weights: Uint8Array,
	tokenizer: string,
	config: string,
	settings?: string,
): Uint8Array<ArrayBuffer> {
	return importTensors(readCheckpoint(weights), tokenizer, config, settings)
}

/**
 * Imports a Hugging Face Llama base model saved as shards beside a `model.safetensors.index.json`
 * into the bytes of a GGUF base file.
 *
 * @remarks
 * Reads the tensors with `readShards` and imports them as `importTensors` states. The result equals
 * `importBase` over the same tensors saved as one file, byte for byte. Thrown as `readShards` and
 * `importTensors` state.
 *
 * @param index - The `model.safetensors.index.json` text
 * @param shards - Each shard's bytes, by the file name the index gives it
 * @param tokenizer - The `tokenizer.json` text
 * @param config - The `config.json` text
 * @param settings - The `tokenizer_config.json` text, when the checkpoint holds one
 * @returns The GGUF file's bytes
 *
 * @example
 * ```ts
 * const base = importShards(indexText, new Map([['model-00001-of-00002.safetensors', first], ['model-00002-of-00002.safetensors', second]]), tokenizerText, configText)
 * ```
 */
export function importShards(
	index: string,
	shards: ReadonlyMap<string, Uint8Array>,
	tokenizer: string,
	config: string,
	settings?: string,
): Uint8Array<ArrayBuffer> {
	return importTensors(readShards(index, shards), tokenizer, config, settings)
}

/**
 * Builds GPT-2's byte-level alphabet: the character that stands for each byte value.
 *
 * @remarks
 * Printable bytes stand for themselves; every other byte takes a code point from 256 up, in byte
 * order, as the Hugging Face `ByteLevel` pre-tokenizer maps them.
 *
 * @returns The character for each byte, indexed by byte value
 *
 * @example
 * ```ts
 * buildByteTable()[32] // 'Ġ'
 * ```
 */
export function buildByteTable(): readonly string[] {
	const bytes = Array.from({ length: 256 }, (_, byte) => byte)
	const shifted = bytes.filter((byte) => !matchesPrintable(byte))
	return bytes.map((byte) =>
		String.fromCodePoint(matchesPrintable(byte) ? byte : 256 + shifted.indexOf(byte)),
	)
}

/**
 * Splits text into the pieces a pattern matches and the non-empty gaps between them, in order.
 *
 * @remarks
 * The pattern carries the `g` flag. Every character of the text lands in exactly one piece.
 *
 * @param text - The text to split
 * @param pattern - The global pattern
 * @returns The pieces, in order
 *
 * @example
 * ```ts
 * splitPieces('ab12', /\p{N}/gu) // ['ab', '1', '2']
 * ```
 */
export function splitPieces(text: string, pattern: RegExp): readonly string[] {
	const bounds = Array.from(text.matchAll(pattern), (match) => [
		match.index,
		match.index + match[0].length,
	]).flat()
	const cuts = [0, ...bounds, text.length]
	return cuts
		.slice(1)
		.map((end, index) => text.slice(cuts[index] ?? 0, end))
		.filter((piece) => piece.length > 0)
}

/**
 * Finds the adjacent pair of symbols a BPE merge list ranks first, leftmost on a tie.
 *
 * @param symbols - The word's symbols
 * @param ranks - Each merge, as `"a b"`, by rank
 * @returns The index of the pair's left symbol, or undefined when no adjacent pair has a rank
 *
 * @example
 * ```ts
 * findMergePair(['a', 'b', 'c'], new Map([['b c', 0]])) // 1
 * ```
 */
export function findMergePair(
	symbols: readonly string[],
	ranks: ReadonlyMap<string, number>,
): number | undefined {
	const ranked = symbols
		.slice(1)
		.map((right, index) => [index, ranks.get(`${symbols[index] ?? ''} ${right}`)] as const)
		.filter((entry): entry is readonly [number, number] => entry[1] !== undefined)
	return ranked.reduce<readonly [number, number] | undefined>(
		(best, entry) => (best === undefined || entry[1] < best[1] ? entry : best),
		undefined,
	)?.[0]
}

/**
 * Checks whether a text's UTF-8 length lets its encoding hold at most a token limit.
 *
 * @remarks
 * Each token stands for at most the tokenizer's `span` bytes of the text, so a text of more than
 * `limit * span` UTF-8 bytes encodes to more than `limit` tokens. Call this before `encode` to refuse
 * such a text without encoding it; a `true` does not promise the encoding fits, which only its
 * length decides. No text holds fewer UTF-8 bytes than UTF-16 code units, so a text whose `length`
 * passes the bound is refused before its bytes are counted.
 *
 * @param tokenizer - The tokenizer that would encode the text
 * @param text - The text
 * @param limit - The most tokens the encoding may hold
 * @returns True if the text holds at most `limit * tokenizer.span` UTF-8 bytes; false otherwise,
 * when its encoding holds more than `limit` tokens
 *
 * @example
 * ```ts
 * matchesTokenBound(backbone.tokenizer, 'a'.repeat(10_000_000), backbone.limit) // false
 * ```
 */
export function matchesTokenBound(
	tokenizer: TokenizerInterface,
	text: string,
	limit: number,
): boolean {
	const bound = limit * tokenizer.span
	return text.length <= bound && UTF8_ENCODER.encode(text).length <= bound
}

/**
 * Escapes text so a regular expression matches it literally.
 *
 * @remarks
 * Escapes only the syntax characters and `/`, which a pattern with the `u` flag admits as escapes.
 *
 * @param text - The text
 * @returns The escaped pattern source
 *
 * @example
 * ```ts
 * escapePattern('<|im_start|>') // '<\\|im_start\\|>'
 * ```
 */
export function escapePattern(text: string): string {
	return text.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&')
}

/**
 * Checks a byte-level BPE vocabulary for what encoding and decoding rely on.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the token types do not pair one to one with the tokens, a token
 * repeats, a merge is not two tokens whose join is a token, `begin` or a member of `ends` is not a
 * token id, or `prepend` holds with no `begin`. A vocabulary may lack the character of some byte
 * values, as SmolLM2's lacks those of control bytes such as `0x04`; the tokenizer then refuses only
 * text that holds such a byte.
 *
 * @param tokens - The tokens, by id
 * @param types - Each token's type, by id
 * @param merges - The merges, each as `"a b"`, in rank order
 * @param begin - The beginning-of-sequence id, if any
 * @param prepend - If `true`, every encoding opens with `begin`; if `false`, none does
 * @param ends - The end-of-generation ids the vocabulary declares
 *
 * @example
 * ```ts
 * checkVocabulary(['a', 'a'], [1, 1], [], undefined, false, []) // throws: a token repeats
 * ```
 */
export function checkVocabulary(
	tokens: readonly string[],
	types: readonly number[],
	merges: readonly string[],
	begin: number | undefined,
	prepend: boolean,
	ends: readonly number[],
): void {
	const known = new Set(tokens)
	const broken = merges.find((merge) => {
		const parts = merge.split(' ')
		const [left, right] = parts
		return (
			parts.length !== 2 ||
			left === undefined ||
			right === undefined ||
			!known.has(left) ||
			!known.has(right) ||
			!known.has(`${left}${right}`)
		)
	})
	const faults = [
		types.length === tokens.length
			? undefined
			: `${types.length} token types for ${tokens.length} tokens`,
		known.size === tokens.length ? undefined : 'a token that repeats',
		broken === undefined
			? undefined
			: `the merge ${quoteFaultText(broken)}, which is not two tokens joining into a token`,
		begin === undefined || (Number.isInteger(begin) && begin >= 0 && begin < tokens.length)
			? undefined
			: `the beginning-of-sequence id ${String(begin)}, which is not a token id`,
		prepend && begin === undefined
			? 'a prepended beginning-of-sequence token with no id'
			: undefined,
		...ends
			.filter((id) => !(Number.isInteger(id) && id >= 0 && id < tokens.length))
			.map((id) => `the end-of-generation id ${String(id)}, which is not a token id`),
	].filter((fault) => fault !== undefined)
	if (faults.length > 0) {
		throw new InferError(`The tokenizer vocabulary holds ${faults.join('; ')}.`, {
			code: 'FORMAT',
			context: { faults },
		})
	}
}

/**
 * Collects every token id that ends a generation: the declared ids, and each token whose text
 * `END_TOKEN_NAMES` lists, as llama.cpp's vocabulary loader builds its end-of-generation set.
 *
 * @remarks
 * A token's text matches whatever its type, as llama.cpp matches it. The ids are not checked against
 * the vocabulary; `checkVocabulary` checks them.
 *
 * @param tokens - The tokens, by id
 * @param ids - The end-of-sequence, end-of-turn, and end-of-message ids the vocabulary declares
 * @returns The ids, ascending, each once
 *
 * @example
 * ```ts
 * collectEndTokens(['<|endoftext|>', 'a', '<|im_end|>'], [1]) // [0, 1, 2]
 * ```
 */
export function collectEndTokens(
	tokens: readonly string[],
	ids: readonly number[],
): readonly number[] {
	const names = new Set(END_TOKEN_NAMES)
	const named = tokens.flatMap((token, id) => (names.has(token) ? [id] : []))
	return [...new Set([...ids, ...named])].toSorted((one, two) => one - two)
}

/**
 * Encodes a non-negative integer as unsigned LEB128 bytes, the WebAssembly binary format's form of
 * an unsigned integer.
 *
 * @param value - A non-negative safe integer
 * @returns The bytes, low group first
 *
 * @example
 * ```ts
 * encodeUnsigned(624485) // [0xe5, 0x8e, 0x26]
 * ```
 */
export function encodeUnsigned(value: number): readonly number[] {
	const low = value % 128
	const rest = Math.floor(value / 128)
	return rest === 0 ? [low] : [low + 128, ...encodeUnsigned(rest)]
}

/**
 * Encodes a 32-bit integer as signed LEB128 bytes, the WebAssembly binary format's form of a signed
 * integer.
 *
 * @param value - An integer from -2^31 to 2^31 - 1
 * @returns The bytes, low group first
 *
 * @example
 * ```ts
 * encodeSigned(-123456) // [0xc0, 0xbb, 0x78]
 * ```
 */
export function encodeSigned(value: number): readonly number[] {
	const low = value & 0x7f
	const rest = value >> 7
	const final = (rest === 0 && (low & 0x40) === 0) || (rest === -1 && (low & 0x40) !== 0)
	return final ? [low] : [low | 0x80, ...encodeSigned(rest)]
}

/**
 * Encodes a name as the WebAssembly binary format's length-prefixed UTF-8 vector.
 *
 * @example
 * ```ts
 * encodeName('env') // [3, 0x65, 0x6e, 0x76]
 * ```
 */
export function encodeName(name: string): readonly number[] {
	const bytes = [...new TextEncoder().encode(name)]
	return [...encodeUnsigned(bytes.length), ...bytes]
}

/**
 * Encodes a vector of already encoded entries: their count, then each entry's bytes in order.
 *
 * @example
 * ```ts
 * encodeVector([[1, 2], [3]]) // [2, 1, 2, 3]
 * ```
 */
export function encodeVector(entries: ReadonlyArray<readonly number[]>): readonly number[] {
	return [...encodeUnsigned(entries.length), ...entries.flat()]
}

/**
 * Encodes a module section: its id, its byte length, then its content.
 *
 * @example
 * ```ts
 * encodeSection(3, [1, 0]) // [3, 2, 1, 0]
 * ```
 */
export function encodeSection(id: number, content: readonly number[]): readonly number[] {
	return [id, ...encodeUnsigned(content.length), ...content]
}

/**
 * Encodes a number as the four little-endian bytes of its nearest single-precision value.
 *
 * @example
 * ```ts
 * encodeFloat32(1) // [0, 0, 0x80, 0x3f]
 * ```
 */
export function encodeFloat32(value: number): readonly number[] {
	const view = new DataView(new ArrayBuffer(4))
	view.setFloat32(0, value, true)
	return [...new Uint8Array(view.buffer)]
}

/**
 * Encodes a number as the eight little-endian bytes of its double-precision value.
 *
 * @example
 * ```ts
 * encodeFloat64(1) // [0, 0, 0, 0, 0, 0, 0xf0, 0x3f]
 * ```
 */
export function encodeFloat64(value: number): readonly number[] {
	const view = new DataView(new ArrayBuffer(8))
	view.setFloat64(0, value, true)
	return [...new Uint8Array(view.buffer)]
}

/**
 * Emits one SIMD instruction: the prefix byte, then the opcode as an unsigned LEB128 integer.
 *
 * @example
 * ```ts
 * emitSimd(WASM_SIMD.madd) // [0xfd, 0x85, 0x02]
 * ```
 */
export function emitSimd(opcode: number): readonly number[] {
	return [WASM_OPCODES.simd, ...encodeUnsigned(opcode)]
}

/**
 * Emits `local.get` of one local.
 *
 * @example
 * ```ts
 * emitGet(3) // [0x20, 3]
 * ```
 */
export function emitGet(index: number): readonly number[] {
	return [WASM_OPCODES.localGet, ...encodeUnsigned(index)]
}

/**
 * Emits `local.set` of one local.
 *
 * @example
 * ```ts
 * emitSet(3) // [0x21, 3]
 * ```
 */
export function emitSet(index: number): readonly number[] {
	return [WASM_OPCODES.localSet, ...encodeUnsigned(index)]
}

/**
 * Emits `i32.const` of one integer.
 *
 * @example
 * ```ts
 * emitConstant(-1) // [0x41, 0x7f]
 * ```
 */
export function emitConstant(value: number): readonly number[] {
	return [WASM_OPCODES.i32Const, ...encodeSigned(value)]
}

/**
 * Emits a local plus a constant onto the stack, leaving out the add when the constant is zero.
 *
 * @example
 * ```ts
 * emitOffset(3, 0) // [0x20, 3]
 * ```
 */
export function emitOffset(index: number, value: number): readonly number[] {
	return value === 0
		? emitGet(index)
		: [...emitGet(index), ...emitConstant(value), WASM_OPCODES.i32Add]
}

/**
 * Emits a local increased in place by a constant.
 *
 * @example
 * ```ts
 * emitIncrement(3, 16) // [0x20, 3, 0x41, 16, 0x6a, 0x21, 3]
 * ```
 */
export function emitIncrement(index: number, value: number): readonly number[] {
	return [...emitOffset(index, value), ...emitSet(index)]
}

/**
 * Emits the sum of two locals onto the stack.
 *
 * @example
 * ```ts
 * emitAddress(1, 2) // [0x20, 1, 0x20, 2, 0x6a]
 * ```
 */
export function emitAddress(base: number, offset: number): readonly number[] {
	return [...emitGet(base), ...emitGet(offset), WASM_OPCODES.i32Add]
}

/**
 * Emits a loop that ends once its exit condition holds: a block around a loop whose head branches
 * out when the condition's `i32` is not zero, then runs the body and branches back.
 *
 * @param exit - Instructions that leave one `i32` on the stack, not zero to end the loop
 * @param body - Instructions that run once per pass
 *
 * @example
 * ```ts
 * emitLoop(emitGet(0), []) // [0x02, 0x40, 0x03, 0x40, 0x20, 0, 0x0d, 1, 0x0c, 0, 0x0b, 0x0b]
 * ```
 */
export function emitLoop(exit: readonly number[], body: readonly number[]): readonly number[] {
	const { block, loop, brIf, br, end } = WASM_OPCODES
	const { empty } = WASM_TYPES
	return [block, empty, loop, empty, ...exit, brIf, 1, ...body, br, 0, end, end]
}

/**
 * Emits a `v128` constant of sixteen zero bytes.
 *
 * @example
 * ```ts
 * emitZero().length // 18
 * ```
 */
export function emitZero(): readonly number[] {
	return [...emitSimd(WASM_SIMD.const), ...Array.from({ length: 16 }, () => 0)]
}

/**
 * Emits `v128.load` with a 4-byte alignment hint and no offset.
 *
 * @example
 * ```ts
 * emitLoad() // [0xfd, 0, 2, 0]
 * ```
 */
export function emitLoad(): readonly number[] {
	return [...emitSimd(WASM_SIMD.load), 2, 0]
}

/**
 * Emits `v128.store` with a 4-byte alignment hint and no offset.
 *
 * @example
 * ```ts
 * emitStore() // [0xfd, 0x0b, 2, 0]
 * ```
 */
export function emitStore(): readonly number[] {
	return [...emitSimd(WASM_SIMD.store), 2, 0]
}

/**
 * Emits one lane of an `f32x4` local as an `f32` on the stack.
 *
 * @example
 * ```ts
 * emitLane(23, 2) // [0x20, 23, 0xfd, 0x1f, 2]
 * ```
 */
export function emitLane(sum: number, lane: number): readonly number[] {
	return [...emitGet(sum), ...emitSimd(WASM_SIMD.extract), lane]
}

/**
 * Emits the horizontal sum of an `f32x4` local as one `f32`: (lane 0 + lane 1) + (lane 2 + lane 3).
 *
 * @example
 * ```ts
 * emitReduce(23).length // 23
 * ```
 */
export function emitReduce(sum: number): readonly number[] {
	const { f32Add } = WASM_OPCODES
	return [
		...emitLane(sum, 0),
		...emitLane(sum, 1),
		f32Add,
		...emitLane(sum, 2),
		...emitLane(sum, 3),
		f32Add,
		f32Add,
	]
}

/**
 * Emits one multiply-add of three `f32x4` operand sequences, `left * right + sum`, left on the
 * stack.
 *
 * @remarks
 * The strict mode multiplies, then adds, so every host rounds twice and agrees bit for bit. The fast
 * mode emits `f32x4.relaxed_madd`, which a host may fuse into one rounding.
 *
 * @param strict - If `true`, emits `f32x4.mul` then `f32x4.add`; if `false`, emits
 * `f32x4.relaxed_madd`
 *
 * @example
 * ```ts
 * emitMultiplyAdd(true, emitGet(1), emitGet(2), emitGet(3)).length // 10
 * ```
 */
export function emitMultiplyAdd(
	strict: boolean,
	left: readonly number[],
	right: readonly number[],
	sum: readonly number[],
): readonly number[] {
	return strict
		? [...sum, ...left, ...right, ...emitSimd(WASM_SIMD.mul), ...emitSimd(WASM_SIMD.add)]
		: [...left, ...right, ...sum, ...emitSimd(WASM_SIMD.madd)]
}

/**
 * Emits the load of four weight columns of one band row into that row's lane local.
 *
 * @remarks
 * A BF16 weight takes 2 bytes, so its row address advances by half the input's column bytes. The
 * four 16-bit values widen to 32-bit lanes and shift left by 16, which is each value's exact `f32`.
 *
 * @param band - The band row to load
 * @param bfloat - If `true`, loads BF16 weights and widens them; if `false`, loads `F32` weights
 *
 * @example
 * ```ts
 * emitWeight(0).at(-2) // 0x21, the set of the band's lane
 * ```
 */
export function emitWeight(band: number, bfloat = false): readonly number[] {
	const { band: first, column, lane } = MULTIPLY_LOCALS
	const { i32Add, i32ShrU } = WASM_OPCODES
	const load = bfloat
		? [
				...emitGet(first + band),
				...emitGet(column),
				...emitConstant(1),
				i32ShrU,
				i32Add,
				...emitAccess(emitSimd(WASM_SIMD.load64Zero), 0, 0),
				...emitSimd(WASM_SIMD.i32LowU),
				...emitConstant(16),
				...emitSimd(WASM_SIMD.i32Shl),
			]
		: [...emitAddress(first + band, column), ...emitLoad()]
	return [...load, ...emitSet(lane + band)]
}

/**
 * Emits the load of four input columns of one group token into the value local.
 *
 * @example
 * ```ts
 * emitInput(0).at(-2) // 0x21, the set of the value local
 * ```
 */
export function emitInput(group: number): readonly number[] {
	const { group: first, column, value } = MULTIPLY_LOCALS
	return [...emitAddress(first + group, column), ...emitLoad(), ...emitSet(value)]
}

/**
 * Emits `sum += lane * value` for the accumulator of one band row and one group token.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 *
 * @example
 * ```ts
 * emitAccumulate(true, 1, 2).at(-1) // 29, the accumulator of band 1 and group 2
 * ```
 */
export function emitAccumulate(strict: boolean, band: number, group: number): readonly number[] {
	const { sum, lane, value } = MULTIPLY_LOCALS
	const local = sum + band * KERNEL_GROUP + group
	return [
		...emitMultiplyAdd(strict, emitGet(lane + band), emitGet(value), emitGet(local)),
		...emitSet(local),
	]
}

/**
 * Emits the store of one accumulator to `output[(token + group) * stride + row + band]`.
 *
 * @example
 * ```ts
 * emitResult(0, 0).at(-3) // 0x38, f32.store
 * ```
 */
export function emitResult(band: number, group: number): readonly number[] {
	const { output, token, stride, row, sum } = MULTIPLY_LOCALS
	const { i32Mul, i32Add, i32Shl, f32Store } = WASM_OPCODES
	return [
		...emitGet(output),
		...emitOffset(token, group),
		...emitGet(stride),
		i32Mul,
		...emitOffset(row, band),
		i32Add,
		...emitConstant(2),
		i32Shl,
		i32Add,
		...emitReduce(sum + band * KERNEL_GROUP + group),
		f32Store,
		2,
		0,
	]
}

/**
 * Emits the reduction loop of one register tile, which walks the input bytes from 0 to `limit` in
 * steps of four columns.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 * @param height - The band rows the tile holds
 * @param width - The group tokens the tile holds
 * @param bfloat - If `true`, the weights are BF16; if `false`, `F32`
 *
 * @example
 * ```ts
 * emitReduction(true, 2, 4)[0] // 0x41, the column's reset
 * ```
 */
export function emitReduction(
	strict: boolean,
	height: number,
	width: number,
	bfloat = false,
): readonly number[] {
	const { column, limit } = MULTIPLY_LOCALS
	const bands = Array.from({ length: height }, (_, band) => band)
	const groups = Array.from({ length: width }, (_, group) => group)
	const body = [
		...bands.flatMap((band) => emitWeight(band, bfloat)),
		...groups.flatMap((group) => [
			...emitInput(group),
			...bands.flatMap((band) => emitAccumulate(strict, band, group)),
		]),
		...emitIncrement(column, 16),
	]
	return [
		...emitConstant(0),
		...emitSet(column),
		...emitLoop([...emitGet(column), ...emitGet(limit), WASM_OPCODES.i32GeS], body),
	]
}

/**
 * Emits the loop over the current tile's groups of `width` tokens for a band of `height` rows.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 *
 * @param bfloat - If `true`, the weights are BF16; if `false`, `F32`
 *
 * @example
 * ```ts
 * emitGroups(true, 1, 1)[0] // 0x02, the loop's block
 * ```
 */
export function emitGroups(
	strict: boolean,
	height: number,
	width: number,
	bfloat = false,
): readonly number[] {
	const { input, token, span, stop, group: first, sum } = MULTIPLY_LOCALS
	const { i32Mul, i32Add, i32GtS } = WASM_OPCODES
	const bands = Array.from({ length: height }, (_, band) => band)
	const groups = Array.from({ length: width }, (_, group) => group)
	const pointers = groups.flatMap((group) => [
		...emitGet(input),
		...emitOffset(token, group),
		...emitGet(span),
		i32Mul,
		i32Add,
		...emitSet(first + group),
	])
	const zeros = bands.flatMap((band) =>
		groups.flatMap((group) => [...emitZero(), ...emitSet(sum + band * KERNEL_GROUP + group)]),
	)
	const stores = bands.flatMap((band) => groups.flatMap((group) => emitResult(band, group)))
	return emitLoop(
		[...emitOffset(token, width), ...emitGet(stop), i32GtS],
		[
			...pointers,
			...zeros,
			...emitReduction(strict, height, width, bfloat),
			...stores,
			...emitIncrement(token, width),
		],
	)
}

/**
 * Emits the loop over the share's bands of `height` rows for the current tile.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 *
 * @param bfloat - If `true`, the weights are BF16; if `false`, `F32`
 *
 * @example
 * ```ts
 * emitBands(true, 2)[0] // 0x02, the loop's block
 * ```
 */
export function emitBands(strict: boolean, height: number, bfloat = false): readonly number[] {
	const { weights, row, pitch, end, tile, token, band: first } = MULTIPLY_LOCALS
	const { i32Mul, i32Add, i32GtS } = WASM_OPCODES
	const pointers = Array.from({ length: height }, (_, band) => [
		...emitGet(weights),
		...emitOffset(row, band),
		...emitGet(pitch),
		i32Mul,
		i32Add,
		...emitSet(first + band),
	]).flat()
	return emitLoop(
		[...emitOffset(row, height), ...emitGet(end), i32GtS],
		[
			...pointers,
			...emitGet(tile),
			...emitSet(token),
			...emitGroups(strict, height, KERNEL_GROUP, bfloat),
			...emitGroups(strict, height, 1, bfloat),
			...emitIncrement(row, height),
		],
	)
}

/**
 * Emits the whole body of the kernel's `multiply` function, length-prefixed.
 *
 * @remarks
 * The function computes `output[t * stride + r] = sum over c < columns of weight[r, c] * input[t, c]`
 * for rows `r` in `[start, end)` and every token `t` below `count`, on `F32` weights, or on BF16
 * weights widened as they load, so both run the same arithmetic over the same values. Its loops nest
 * tiles of `KERNEL_TILE` tokens outermost, then bands of `KERNEL_BAND` rows, then groups of
 * `KERNEL_GROUP` tokens, then the reduction four columns at a time, so `columns` must be a multiple
 * of 4. A band of one row catches an odd last row, and a group of one token catches a token count
 * that is not a multiple of 4.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 * @param bfloat - If `true`, the weights are BF16; if `false`, `F32`
 *
 * @example
 * ```ts
 * emitMultiply(true).length > 0 // true
 * ```
 */
export function emitMultiply(strict: boolean, bfloat = false): readonly number[] {
	const { columns, pitch, span, limit, tile, count, stop, start, row } = MULTIPLY_LOCALS
	const { i32Shl, i32GeS, i32LtS, select, end } = WASM_OPCODES
	const locals = encodeVector([
		[14, WASM_TYPES.i32],
		[11, WASM_TYPES.v128],
	])
	const prologue = [
		...emitGet(columns),
		...emitConstant(bfloat ? 1 : 2),
		i32Shl,
		...emitSet(pitch),
		...emitGet(columns),
		...emitConstant(2),
		i32Shl,
		...emitSet(span),
		...emitGet(columns),
		...emitConstant(2),
		i32Shl,
		...emitSet(limit),
		...emitConstant(0),
		...emitSet(tile),
	]
	const bound = [
		...emitOffset(tile, KERNEL_TILE),
		...emitGet(count),
		...emitOffset(tile, KERNEL_TILE),
		...emitGet(count),
		i32LtS,
		select,
		...emitSet(stop),
	]
	const tiles = emitLoop(
		[...emitGet(tile), ...emitGet(count), i32GeS],
		[
			...bound,
			...emitGet(start),
			...emitSet(row),
			...emitBands(strict, KERNEL_BAND, bfloat),
			...emitBands(strict, 1, bfloat),
			...emitIncrement(tile, KERNEL_TILE),
		],
	)
	const body = [...locals, ...prologue, ...tiles, end]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits `f32.const` of a number, rounded to single precision.
 *
 * @example
 * ```ts
 * emitFloat(1) // [0x43, 0, 0, 0x80, 0x3f]
 * ```
 */
export function emitFloat(value: number): readonly number[] {
	return [WASM_OPCODES.f32Const, ...encodeFloat32(value)]
}

/**
 * Emits `i32x4.splat` of an integer constant, so each lane holds its 32 bits.
 *
 * @example
 * ```ts
 * emitWords(0x0f0f0f0f).slice(-2) // [0xfd, 0x11]
 * ```
 */
export function emitWords(value: number): readonly number[] {
	return [...emitConstant(value | 0), ...emitSimd(WASM_SIMD.i32Splat)]
}

/**
 * Emits `v128.const` of sixteen bytes, lane 0 first.
 *
 * @example
 * ```ts
 * emitBytes(Array.from({ length: 16 }, () => 0)) // emitZero()
 * ```
 */
export function emitBytes(bytes: readonly number[]): readonly number[] {
	return [...emitSimd(WASM_SIMD.const), ...bytes]
}

/**
 * Emits one memory instruction with an alignment exponent and a constant byte offset.
 *
 * @param opcode - The instruction's bytes, such as `[WASM_OPCODES.i32Load]` or
 * `emitSimd(WASM_SIMD.load)`
 * @param align - The alignment exponent the instruction hints
 * @param offset - The constant byte offset added to the address on the stack
 *
 * @example
 * ```ts
 * emitAccess([WASM_OPCODES.i32Load], 2, 4) // [0x28, 2, 4]
 * ```
 */
export function emitAccess(
	opcode: readonly number[],
	align: number,
	offset: number,
): readonly number[] {
	return [...opcode, align, ...encodeUnsigned(offset)]
}

/**
 * Emits a `v128.load` of the sixteen bytes at an address plus a constant offset, with no alignment
 * hint.
 *
 * @param address - Instructions that leave the base address on the stack
 * @param offset - The constant byte offset
 *
 * @example
 * ```ts
 * emitVector(emitGet(15), 2) // [0x20, 15, 0xfd, 0, 0, 2]
 * ```
 */
export function emitVector(address: readonly number[], offset: number): readonly number[] {
	return [...address, ...emitAccess(emitSimd(WASM_SIMD.load), 0, offset)]
}

/**
 * Emits the exact single-precision value of the half-precision value whose bits a local holds.
 *
 * @remarks
 * It moves the magnitude bits into a single-precision value's exponent and fraction, which reads
 * the value times 2^-112 exactly for a normal and a subnormal alike, multiplies by 2^112, and puts
 * the sign back. It matches `widenHalf` on every finite half-precision value.
 *
 * @example
 * ```ts
 * emitWiden(19).at(-1) // 0xbe, f32.reinterpret_i32
 * ```
 */
export function emitWiden(bits: number): readonly number[] {
	const { i32And, i32Shl, i32Or, f32Mul, f32ReinterpretI32, i32ReinterpretF32 } = WASM_OPCODES
	return [
		...emitGet(bits),
		...emitConstant(0x7fff),
		i32And,
		...emitConstant(13),
		i32Shl,
		f32ReinterpretI32,
		...emitFloat(2 ** 112),
		f32Mul,
		i32ReinterpretF32,
		...emitGet(bits),
		...emitConstant(0x8000),
		i32And,
		...emitConstant(16),
		i32Shl,
		i32Or,
		f32ReinterpretI32,
	]
}

/**
 * Emits the exact single-precision value of the little-endian half-precision value at a local's
 * address plus a constant offset, through a scratch `i32` local.
 *
 * @example
 * ```ts
 * emitHalf(15, 208, 19).slice(0, 5) // [0x20, 15, 0x2f, 1, 0xd0]
 * ```
 */
export function emitHalf(base: number, offset: number, scratch: number): readonly number[] {
	return [
		...emitGet(base),
		...emitAccess([WASM_OPCODES.i32Load16U], 1, offset),
		...emitSet(scratch),
		...emitWiden(scratch),
	]
}

/**
 * Emits ggml's `fp32_to_fp16` of the single-precision value a local holds, rounding to the nearest
 * half-precision value with ties to even, and widens the result back, leaving it on the stack.
 *
 * @remarks
 * `word` and `shifted` are scratch `i32` locals, `base` a scratch `f32` local, and `bias` a scratch
 * `i32` local. It mirrors `fp32_to_fp16` of llama.cpp's `ggml-impl.h`: the value's magnitude scaled
 * by 2^112 then 2^-110, plus a bias that rounds at the half-precision fraction, an overflow giving
 * the infinity of its sign. `emitWiden` reads finite values only, so the half-precision infinity an
 * overflow rounds to is replaced by a single-precision infinity of the same sign. It matches
 * `roundHalf` on every finite value.
 *
 * @example
 * ```ts
 * emitRoundHalf(21, 12, 13, 20, 14).at(-1) // 0x1b, select
 * ```
 */
export function emitRoundHalf(
	value: number,
	word: number,
	shifted: number,
	base: number,
	bias: number,
): readonly number[] {
	const opcodes = WASM_OPCODES
	return [
		...emitGet(value),
		opcodes.i32ReinterpretF32,
		...emitSet(word),
		...emitGet(word),
		...emitGet(word),
		opcodes.i32Add,
		...emitSet(shifted),
		...emitGet(value),
		opcodes.f32Abs,
		...emitFloat(2 ** 112),
		opcodes.f32Mul,
		...emitFloat(2 ** -110),
		opcodes.f32Mul,
		...emitSet(base),
		...emitGet(shifted),
		...emitConstant(0xff000000 | 0),
		opcodes.i32And,
		...emitSet(bias),
		...emitConstant(0x71000000),
		...emitGet(bias),
		...emitGet(bias),
		...emitConstant(0x71000000),
		opcodes.i32LtU,
		opcodes.select,
		...emitConstant(1),
		opcodes.i32ShrU,
		...emitConstant(0x07800000),
		opcodes.i32Add,
		opcodes.f32ReinterpretI32,
		...emitGet(base),
		opcodes.f32Add,
		opcodes.i32ReinterpretF32,
		...emitSet(bias),
		...emitGet(word),
		...emitConstant(16),
		opcodes.i32ShrU,
		...emitConstant(0x8000),
		opcodes.i32And,
		...emitConstant(0x7e00),
		...emitGet(bias),
		...emitConstant(13),
		opcodes.i32ShrU,
		...emitConstant(0x7c00),
		opcodes.i32And,
		...emitGet(bias),
		...emitConstant(0xfff),
		opcodes.i32And,
		opcodes.i32Add,
		...emitGet(shifted),
		...emitConstant(0xff000000 | 0),
		opcodes.i32GtU,
		opcodes.select,
		opcodes.i32Or,
		...emitSet(word),
		...emitConstant(0x7f800000),
		...emitGet(word),
		...emitConstant(0x8000),
		opcodes.i32And,
		...emitConstant(16),
		opcodes.i32Shl,
		opcodes.i32Or,
		opcodes.f32ReinterpretI32,
		...emitWiden(word),
		...emitGet(word),
		...emitConstant(0x7fff),
		opcodes.i32And,
		...emitConstant(0x7c00),
		opcodes.i32Eq,
		opcodes.select,
	]
}

/**
 * Emits `p += dot(weight[left], low(a)) + dot(weight[right], high(a))` for one group token of a
 * multiply over quantized blocks, where `a` holds sixteen activation quants of the token's current
 * block from a byte offset.
 *
 * @remarks
 * `i32x4.dot_i16x8_s` adds each pair of adjacent 16-bit products into one lane, so the products of
 * the element at position `i` of a block land in lane `floor((i mod 8) / 2)`, exactly, as the
 * references' `computeLaneSum` reads them.
 *
 * @param group - The group token
 * @param offset - The byte offset of the sixteen quants from the block's first quant
 * @param left - The weight vector, by its position from `MULTIPLY_LOCALS.block.weight`, that
 * multiplies the low eight quants
 * @param right - The weight vector that multiplies the high eight quants
 *
 * @example
 * ```ts
 * emitBlockDots(0, 16, 2, 3).at(-1) // 38, the group's dot local
 * ```
 */
export function emitBlockDots(
	group: number,
	offset: number,
	left: number,
	right: number,
): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	const { i16LowS, i16HighS, i32Dot, i32Add } = WASM_SIMD
	return [
		...emitVector(emitAddress(locals.group + group, locals.quants), offset),
		...emitSet(locals.value),
		...emitGet(locals.dot + group),
		...emitGet(locals.weight + left),
		...emitGet(locals.value),
		...emitSimd(i16LowS),
		...emitSimd(i32Dot),
		...emitSimd(i32Add),
		...emitGet(locals.weight + right),
		...emitGet(locals.value),
		...emitSimd(i16HighS),
		...emitSimd(i32Dot),
		...emitSimd(i32Add),
		...emitSet(locals.dot + group),
	]
}

/**
 * Emits `sum += f32(p) * splat(fround(scale * a))` for one group token of a multiply over quantized
 * blocks: the block's integer lanes, each converted to single precision, times the weight block's
 * scale times the token's activation scale.
 *
 * @example
 * ```ts
 * emitBlockScale(1).at(-1) // 35, the group's accumulator
 * ```
 */
export function emitBlockScale(group: number): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	return [
		...emitGet(locals.sum + group),
		...emitGet(locals.dot + group),
		...emitSimd(WASM_SIMD.convert),
		...emitGet(locals.scale),
		...emitAddress(locals.group + group, locals.scales),
		...emitAccess([WASM_OPCODES.f32Load], 2, 0),
		WASM_OPCODES.f32Mul,
		...emitSimd(WASM_SIMD.splat),
		...emitSimd(WASM_SIMD.mul),
		...emitSimd(WASM_SIMD.add),
		...emitSet(locals.sum + group),
	]
}

/**
 * Emits the step from one quantized block to the next: the weight pointer by the block's bytes, the
 * activation quants by its elements, the activation scale by 4 bytes, and the activation sums by 16.
 *
 * @example
 * ```ts
 * emitBlockStep(34, 32).length // 28
 * ```
 */
export function emitBlockStep(bytes: number, elements: number): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	return [
		...emitIncrement(locals.pointer, bytes),
		...emitIncrement(locals.quants, elements),
		...emitIncrement(locals.scales, 4),
		...emitIncrement(locals.sums, 16),
	]
}

/**
 * Emits the zeroing of each group token's integer lanes.
 *
 * @example
 * ```ts
 * emitBlockClear(1).at(-1) // 38, the first dot local
 * ```
 */
export function emitBlockClear(width: number): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	return Array.from({ length: width }, (_, group) => [
		...emitZero(),
		...emitSet(locals.dot + group),
	]).flat()
}

/**
 * Emits the four weight vectors of 32 signed bytes held as sixteen-lane halves: the low and high
 * eight bytes of each half widened to 16-bit lanes, into the weight vectors 0 to 3.
 *
 * @remarks
 * The `raw` local holds the half; `half` 0 fills vectors 0 and 1, and `half` 1 vectors 2 and 3.
 *
 * @example
 * ```ts
 * emitBlockWiden(1).at(-1) // 45, weight vector 3
 * ```
 */
export function emitBlockWiden(half: number): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	return [
		...emitGet(locals.raw),
		...emitSimd(WASM_SIMD.i16LowS),
		...emitSet(locals.weight + 2 * half),
		...emitGet(locals.raw),
		...emitSimd(WASM_SIMD.i16HighS),
		...emitSet(locals.weight + 2 * half + 1),
	]
}

/**
 * Emits one `Q8_0` block of a multiply over `width` group tokens.
 *
 * @remarks
 * A `block_q8_0` holds its half-precision scale, then 32 signed quants. The block's integer lanes
 * take the dot of the quants with the token's `Q8_0` activation quants, then `emitBlockScale` adds
 * them, scaled, into the accumulators.
 *
 * @example
 * ```ts
 * emitQ8_0Block(4).length > 0 // true
 * ```
 */
export function emitQ8_0Block(width: number): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	const groups = Array.from({ length: width }, (_, group) => group)
	return [
		...emitHalf(locals.pointer, 0, locals.scratch),
		...emitSet(locals.scale),
		...[0, 1].flatMap((half) => [
			...emitVector(emitGet(locals.pointer), 2 + 16 * half),
			...emitSet(locals.raw),
			...emitBlockWiden(half),
		]),
		...emitBlockClear(width),
		...groups.flatMap((group) => [
			...emitBlockDots(group, 0, 0, 1),
			...emitBlockDots(group, 16, 2, 3),
			...emitBlockScale(group),
		]),
		...emitBlockStep(GGUF_BLOCKS.Q8_0.bytes, GGUF_BLOCKS.Q8_0.elements),
	]
}

/**
 * Emits one `Q5_0` block of a multiply over `width` group tokens.
 *
 * @remarks
 * A `block_q5_0` holds its half-precision scale, the 32 fifth bits as one little-endian word, then
 * 16 bytes of low nibbles (elements 0 to 15) and high nibbles (16 to 31). Element `j` reads its
 * nibble with bit `j` of the word as its fifth bit, minus 16, as `dequantize_row_q5_0` does. A
 * swizzle spreads the word's bytes across the lanes, and a mask and a compare turn each lane's bit
 * into 16. The integer lanes then take the dot with the token's `Q8_0` activation quants.
 *
 * @example
 * ```ts
 * emitQ5_0Block(4).length > 0 // true
 * ```
 */
export function emitQ5_0Block(width: number): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	const { and, or, swizzle, i8Eq, i8ShrU, i8Sub } = WASM_SIMD
	const groups = Array.from({ length: width }, (_, group) => group)
	const mask = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128]
	return [
		...emitHalf(locals.pointer, 0, locals.scratch),
		...emitSet(locals.scale),
		...emitGet(locals.pointer),
		...emitAccess([WASM_OPCODES.i32Load], 0, 2),
		...emitSimd(WASM_SIMD.i32Splat),
		...emitSet(locals.bits),
		...[0, 1].flatMap((half) => [
			...emitVector(emitGet(locals.pointer), 6),
			...(half === 0
				? [...emitWords(0x0f0f0f0f), ...emitSimd(and)]
				: [...emitConstant(4), ...emitSimd(i8ShrU)]),
			...emitGet(locals.bits),
			...emitBytes(Array.from({ length: 16 }, (_, lane) => 2 * half + Math.floor(lane / 8))),
			...emitSimd(swizzle),
			...emitBytes(mask),
			...emitSimd(and),
			...emitBytes(mask),
			...emitSimd(i8Eq),
			...emitWords(0x10101010),
			...emitSimd(and),
			...emitSimd(or),
			...emitWords(0x10101010),
			...emitSimd(i8Sub),
			...emitSet(locals.raw),
			...emitBlockWiden(half),
		]),
		...emitBlockClear(width),
		...groups.flatMap((group) => [
			...emitBlockDots(group, 0, 0, 1),
			...emitBlockDots(group, 16, 2, 3),
			...emitBlockScale(group),
		]),
		...emitBlockStep(GGUF_BLOCKS.Q5_0.bytes, GGUF_BLOCKS.Q5_0.elements),
	]
}

/**
 * Emits one `Q4_K` block of a multiply over `width` group tokens.
 *
 * @remarks
 * A `block_q4_K` holds its half-precision scale and minimum scale, 12 bytes of 6-bit sub-block
 * scales and minimums, then 128 bytes of nibbles: each 64 elements take 32 bytes, the low nibbles
 * first. It unpacks the scales and minimums as llama.cpp's `utmp` words read `get_scale_min_k4`, then
 * takes each 32-element sub-block's dot of its nibbles times its scale with the token's `Q8_K`
 * quants. The minimums dot the token's per-32 sums, and each lane adds
 * `fround(f32(p) * fround(d * a)) - fround(f32(m) * fround(dmin * a))`.
 *
 * @example
 * ```ts
 * emitQ4_KBlock(4).length > 0 // true
 * ```
 */
export function emitQ4_KBlock(width: number): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	const opcodes = WASM_OPCODES
	const simd = WASM_SIMD
	const groups = Array.from({ length: width }, (_, group) => group)
	const words = [4, 8, 12].map((offset) => [
		...emitGet(locals.pointer),
		...emitAccess([opcodes.i32Load], 0, offset),
	])
	const [first = [], second = [], third = []] = words
	return [
		...emitHalf(locals.pointer, 0, locals.scratch),
		...emitSet(locals.scale),
		...emitHalf(locals.pointer, 2, locals.scratch),
		...emitSet(locals.shift),
		...first,
		...emitConstant(0x3f3f3f3f),
		opcodes.i32And,
		...emitSet(locals.scalesLow),
		...third,
		...emitConstant(0x0f0f0f0f),
		opcodes.i32And,
		...first,
		...emitConstant(6),
		opcodes.i32ShrU,
		...emitConstant(0x03030303),
		opcodes.i32And,
		...emitConstant(4),
		opcodes.i32Shl,
		opcodes.i32Or,
		...emitSet(locals.scalesHigh),
		...second,
		...emitConstant(0x3f3f3f3f),
		opcodes.i32And,
		...emitSet(locals.minsLow),
		...third,
		...emitConstant(4),
		opcodes.i32ShrU,
		...emitConstant(0x0f0f0f0f),
		opcodes.i32And,
		...second,
		...emitConstant(6),
		opcodes.i32ShrU,
		...emitConstant(0x03030303),
		opcodes.i32And,
		...emitConstant(4),
		opcodes.i32Shl,
		opcodes.i32Or,
		...emitSet(locals.minsHigh),
		...emitBlockClear(width),
		...[0, 1, 2, 3].flatMap((chunk) =>
			[0, 1].flatMap((nibble) => {
				const index = 2 * chunk + nibble
				return [
					...emitGet(index < 4 ? locals.scalesLow : locals.scalesHigh),
					...emitConstant(8 * (index % 4)),
					opcodes.i32ShrU,
					...emitConstant(0xff),
					opcodes.i32And,
					...emitSimd(simd.i16Splat),
					...emitSet(locals.multiplier),
					...[0, 1].flatMap((quarter) => [
						...emitVector(emitGet(locals.pointer), 16 + 32 * chunk + 16 * quarter),
						...(nibble === 0
							? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
							: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
						...emitSet(locals.raw),
						...emitGet(locals.raw),
						...emitSimd(simd.i16LowU),
						...emitGet(locals.multiplier),
						...emitSimd(simd.i16Mul),
						...emitSet(locals.weight),
						...emitGet(locals.raw),
						...emitSimd(simd.i16HighU),
						...emitGet(locals.multiplier),
						...emitSimd(simd.i16Mul),
						...emitSet(locals.weight + 1),
						...groups.flatMap((group) =>
							emitBlockDots(group, 64 * chunk + 32 * nibble + 16 * quarter, 0, 1),
						),
					]),
				]
			}),
		),
		...emitGet(locals.minsLow),
		...emitSimd(simd.i32Splat),
		...emitGet(locals.minsHigh),
		...emitSimd(simd.i32Replace),
		1,
		...emitSimd(simd.i16LowU),
		...emitSet(locals.weight + 2),
		...groups.flatMap((group) => [
			...emitAddress(locals.group + group, locals.scales),
			...emitAccess([opcodes.f32Load], 2, 0),
			...emitSet(locals.factor),
			...emitGet(locals.sum + group),
			...emitGet(locals.dot + group),
			...emitSimd(simd.convert),
			...emitGet(locals.scale),
			...emitGet(locals.factor),
			opcodes.f32Mul,
			...emitSimd(simd.splat),
			...emitSimd(simd.mul),
			...emitGet(locals.weight + 2),
			...emitVector(emitAddress(locals.group + group, locals.sums), 0),
			...emitSimd(simd.i32Dot),
			...emitSimd(simd.convert),
			...emitGet(locals.shift),
			...emitGet(locals.factor),
			opcodes.f32Mul,
			...emitSimd(simd.splat),
			...emitSimd(simd.mul),
			...emitSimd(simd.sub),
			...emitSimd(simd.add),
			...emitSet(locals.sum + group),
		]),
		...emitBlockStep(GGUF_BLOCKS.Q4_K.bytes, GGUF_BLOCKS.Q4_K.elements),
	]
}

/**
 * Emits one `Q6_K` block of a multiply over `width` group tokens.
 *
 * @remarks
 * A `block_q6_K` holds 128 bytes of low nibbles, 64 bytes of high bit pairs, 16 signed 8-bit
 * sub-block scales, then its half-precision scale. Each 16 elements rebuild their 6-bit values from
 * a nibble and a bit pair, minus 32, as `dequantize_row_q6_K` does, times their sub-block's scale,
 * and take the dot with the token's `Q8_K` quants. `emitBlockScale` then adds the lanes, scaled.
 *
 * @example
 * ```ts
 * emitQ6_KBlock(4).length > 0 // true
 * ```
 */
export function emitQ6_KBlock(width: number): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	const simd = WASM_SIMD
	const groups = Array.from({ length: width }, (_, group) => group)
	const runs = [0, 1].flatMap((half) =>
		[0, 1, 2, 3].flatMap((part) => [0, 1].map((quarter) => [half, part, quarter] as const)),
	)
	return [
		...emitHalf(locals.pointer, 208, locals.scratch),
		...emitSet(locals.scale),
		...emitBlockClear(width),
		...runs.flatMap(([half, part, quarter]) => [
			...emitGet(locals.pointer),
			...emitAccess([WASM_OPCODES.i32Load8S], 0, 192 + 8 * half + 2 * part + quarter),
			...emitSimd(simd.i16Splat),
			...emitSet(locals.multiplier),
			...emitVector(emitGet(locals.pointer), 64 * half + 32 * (part % 2) + 16 * quarter),
			...(part < 2
				? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
				: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
			...emitVector(emitGet(locals.pointer), 128 + 32 * half + 16 * quarter),
			...(part === 0 ? [] : [...emitConstant(2 * part), ...emitSimd(simd.i8ShrU)]),
			...emitWords(0x03030303),
			...emitSimd(simd.and),
			...emitConstant(4),
			...emitSimd(simd.i8Shl),
			...emitSimd(simd.or),
			...emitWords(0x20202020),
			...emitSimd(simd.i8Sub),
			...emitSet(locals.raw),
			...emitGet(locals.raw),
			...emitSimd(simd.i16LowS),
			...emitGet(locals.multiplier),
			...emitSimd(simd.i16Mul),
			...emitSet(locals.weight),
			...emitGet(locals.raw),
			...emitSimd(simd.i16HighS),
			...emitGet(locals.multiplier),
			...emitSimd(simd.i16Mul),
			...emitSet(locals.weight + 1),
			...groups.flatMap((group) =>
				emitBlockDots(group, 128 * half + 32 * part + 16 * quarter, 0, 1),
			),
		]),
		...groups.flatMap((group) => emitBlockScale(group)),
		...emitBlockStep(GGUF_BLOCKS.Q6_K.bytes, GGUF_BLOCKS.Q6_K.elements),
	]
}

/**
 * Emits one group step of a multiply over quantized blocks: the group's activation row pointers,
 * zeroed accumulators, the walk over the weight row's blocks, and the stores to
 * `output[(token + group) * stride + row]`.
 *
 * @remarks
 * A quantized activation row holds the quants of every block, then each block's single-precision
 * scale, then, for `Q8_K`, each block's eight 16-bit sums of 32 quants. The walk ends when the block
 * pointer equals the row's end, which holds for a row that ends at the memory's last byte too.
 *
 * @param width - The group tokens the step holds
 * @param block - Emits one block over `width` group tokens
 *
 * @example
 * ```ts
 * emitBlockGroup(1, emitQ8_0Block).at(-1) // 10, the token local's set
 * ```
 */
export function emitBlockGroup(
	width: number,
	block: (width: number) => readonly number[],
): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	const { i32Mul, i32Add, i32Shl, i32Eq, f32Store } = WASM_OPCODES
	const groups = Array.from({ length: width }, (_, group) => group)
	return [
		...groups.flatMap((group) => [
			...emitGet(locals.input),
			...emitOffset(locals.token, group),
			...emitGet(locals.span),
			i32Mul,
			i32Add,
			...emitSet(locals.group + group),
			...emitZero(),
			...emitSet(locals.sum + group),
		]),
		...emitGet(locals.origin),
		...emitSet(locals.pointer),
		...emitConstant(0),
		...emitSet(locals.quants),
		...emitGet(locals.columns),
		...emitSet(locals.scales),
		...emitGet(locals.columns),
		...emitGet(locals.blocks),
		...emitConstant(2),
		i32Shl,
		i32Add,
		...emitSet(locals.sums),
		...emitLoop([...emitGet(locals.pointer), ...emitGet(locals.bound), i32Eq], block(width)),
		...groups.flatMap((group) => [
			...emitGet(locals.output),
			...emitOffset(locals.token, group),
			...emitGet(locals.stride),
			i32Mul,
			...emitGet(locals.row),
			i32Add,
			...emitConstant(2),
			i32Shl,
			i32Add,
			...emitReduce(locals.sum + group),
			f32Store,
			2,
			0,
		]),
		...emitIncrement(locals.token, width),
	]
}

/**
 * Emits the whole body of a multiply over quantized blocks, length-prefixed.
 *
 * @remarks
 * The function takes the `multiply` export's parameters, with `input` the byte address of the
 * quantized activation rows. It computes `output[t * stride + r]` for rows `r` in `[start, end)` and
 * every token `t` below `count`, as the sum over the row's blocks that `block` emits, so `columns`
 * must be a multiple of the block's elements. Its loops nest tiles of `KERNEL_TILE` tokens
 * outermost, then each weight row of the share, then groups of `KERNEL_GROUP` tokens with a
 * one-token tail. It holds no relaxed instruction and takes the same form in the strict and the fast
 * mode, so its bits agree on every host.
 *
 * @param geometry - The weight block: its elements and its bytes
 * @param activation - The bytes one block of the activations takes, as `computeActivationBytes`
 * counts them
 * @param block - Emits one block over a number of group tokens
 *
 * @example
 * ```ts
 * emitBlockMultiply(GGUF_BLOCKS.Q8_0, 36, emitQ8_0Block).length > 0 // true
 * ```
 */
export function emitBlockMultiply(
	geometry: { readonly elements: number; readonly bytes: number },
	activation: number,
	block: (width: number) => readonly number[],
): readonly number[] {
	const locals = MULTIPLY_LOCALS.block
	const { i32Mul, i32Add, i32ShrU, i32GeS, i32GtS, i32LtS, select, end } = WASM_OPCODES
	const declaration = encodeVector([
		[22, WASM_TYPES.i32],
		[3, WASM_TYPES.f32],
		[16, WASM_TYPES.v128],
	])
	const prologue = [
		...emitGet(locals.columns),
		...emitConstant(Math.log2(geometry.elements)),
		i32ShrU,
		...emitSet(locals.blocks),
		...emitGet(locals.blocks),
		...emitConstant(geometry.bytes),
		i32Mul,
		...emitSet(locals.pitch),
		...emitGet(locals.blocks),
		...emitConstant(activation),
		i32Mul,
		...emitSet(locals.span),
		...emitConstant(0),
		...emitSet(locals.tile),
	]
	const rows = emitLoop(
		[...emitGet(locals.row), ...emitGet(locals.end), i32GeS],
		[
			...emitGet(locals.weights),
			...emitGet(locals.row),
			...emitGet(locals.pitch),
			i32Mul,
			i32Add,
			...emitSet(locals.origin),
			...emitGet(locals.origin),
			...emitGet(locals.pitch),
			i32Add,
			...emitSet(locals.bound),
			...emitGet(locals.tile),
			...emitSet(locals.token),
			...emitLoop(
				[...emitOffset(locals.token, KERNEL_GROUP), ...emitGet(locals.stop), i32GtS],
				emitBlockGroup(KERNEL_GROUP, block),
			),
			...emitLoop(
				[...emitOffset(locals.token, 1), ...emitGet(locals.stop), i32GtS],
				emitBlockGroup(1, block),
			),
			...emitIncrement(locals.row, 1),
		],
	)
	const tiles = emitLoop(
		[...emitGet(locals.tile), ...emitGet(locals.count), i32GeS],
		[
			...emitOffset(locals.tile, KERNEL_TILE),
			...emitGet(locals.count),
			...emitOffset(locals.tile, KERNEL_TILE),
			...emitGet(locals.count),
			i32LtS,
			select,
			...emitSet(locals.stop),
			...emitGet(locals.start),
			...emitSet(locals.row),
			...rows,
			...emitIncrement(locals.tile, KERNEL_TILE),
		],
	)
	const body = [...declaration, ...prologue, ...tiles, end]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits the narrowing of a quantizer's four integer vectors to sixteen signed bytes, stored at the
 * current quants pointer plus a constant offset.
 *
 * @example
 * ```ts
 * emitNarrow(16).slice(-3) // [0x0b, 0, 16], the store and its offset
 * ```
 */
export function emitNarrow(offset: number): readonly number[] {
	const { quants, lanes } = MULTIPLY_LOCALS.quantize
	return [
		...emitGet(quants),
		...emitGet(lanes),
		...emitGet(lanes + 1),
		...emitSimd(WASM_SIMD.i16Narrow),
		...emitGet(lanes + 2),
		...emitGet(lanes + 3),
		...emitSimd(WASM_SIMD.i16Narrow),
		...emitSimd(WASM_SIMD.i8Narrow),
		...emitAccess(emitSimd(WASM_SIMD.store), 0, offset),
	]
}

/**
 * Emits the rounding of a quantizer's `vector` local half away from zero, as C's `roundf` rounds,
 * into one of its integer vectors.
 *
 * @remarks
 * It adds to the truncated value the sign of the value wherever the dropped fraction is at least
 * one half, then converts each lane to a 32-bit integer.
 *
 * @example
 * ```ts
 * emitRoundAway(26).at(-1) // 26, the integer vector's set
 * ```
 */
export function emitRoundAway(target: number): readonly number[] {
	const { vector, whole } = MULTIPLY_LOCALS.quantize
	const simd = WASM_SIMD
	return [
		...emitGet(vector),
		...emitSimd(simd.trunc),
		...emitSet(whole),
		...emitGet(whole),
		...emitGet(vector),
		...emitGet(whole),
		...emitSimd(simd.sub),
		...emitSimd(simd.abs),
		...emitBytes([0, 1, 2, 3].flatMap(() => encodeFloat32(0.5))),
		...emitSimd(simd.ge),
		...emitGet(vector),
		...emitWords(0x80000000),
		...emitSimd(simd.and),
		...emitBytes([0, 1, 2, 3].flatMap(() => encodeFloat32(1))),
		...emitSimd(simd.or),
		...emitSimd(simd.and),
		...emitSimd(simd.add),
		...emitSimd(simd.truncate),
		...emitSet(target),
	]
}

/**
 * Emits one block of the `Q8_0` activation quantizer, as `quantize_row_q8_0_ref` quantizes 32
 * values.
 *
 * @remarks
 * The scale is `amax / 127`, stored as its half-precision rounding, and each value multiplied by
 * `1 / scale` rounds half away from zero. An all-zero block takes a zero scale and zero quants.
 *
 * @example
 * ```ts
 * emitQ8_0Quantize().length > 0 // true
 * ```
 */
export function emitQ8_0Quantize(): readonly number[] {
	const locals = MULTIPLY_LOCALS.quantize
	const opcodes = WASM_OPCODES
	const simd = WASM_SIMD
	return [
		...emitVector(emitGet(locals.source), 0),
		...emitSimd(simd.abs),
		...[1, 2, 3, 4, 5, 6, 7].flatMap((part) => [
			...emitVector(emitGet(locals.source), 16 * part),
			...emitSimd(simd.abs),
			...emitSimd(simd.max),
		]),
		...emitSet(locals.vector),
		...emitLane(locals.vector, 0),
		...emitLane(locals.vector, 1),
		opcodes.f32Max,
		...emitLane(locals.vector, 2),
		...emitLane(locals.vector, 3),
		opcodes.f32Max,
		opcodes.f32Max,
		...emitSet(locals.peak),
		...emitGet(locals.peak),
		...emitFloat(127),
		opcodes.f32Div,
		...emitSet(locals.step),
		...emitFloat(1),
		...emitGet(locals.step),
		opcodes.f32Div,
		...emitFloat(0),
		...emitGet(locals.step),
		...emitFloat(0),
		opcodes.f32Ne,
		opcodes.select,
		...emitSet(locals.inverse),
		...emitGet(locals.scales),
		...emitRoundHalf(locals.step, locals.word, locals.shifted, locals.base, locals.bias),
		opcodes.f32Store,
		2,
		0,
		...emitGet(locals.inverse),
		...emitSimd(simd.splat),
		...emitSet(locals.multiplier),
		...[0, 1].flatMap((half) => [
			...[0, 1, 2, 3].flatMap((part) => [
				...emitVector(emitGet(locals.source), 64 * half + 16 * part),
				...emitGet(locals.multiplier),
				...emitSimd(simd.mul),
				...emitSet(locals.vector),
				...emitRoundAway(locals.lanes + part),
			]),
			...emitNarrow(16 * half),
		]),
		...emitIncrement(locals.source, 128),
		...emitIncrement(locals.quants, 32),
		...emitIncrement(locals.scales, 4),
	]
}

/**
 * Emits one block of the `Q8_K` activation quantizer, as `quantize_row_q8_K_ref` quantizes 256
 * values.
 *
 * @remarks
 * `max` is the first value of the largest magnitude. The scale is `1 / iscale` with
 * `iscale = -127 / max`, and each value times `iscale` rounds to the nearest integer, ties to even,
 * at most 127. A block whose largest magnitude is below 1e-30 takes a zero scale and zero quants.
 * Each run of 32 quants also stores its sum as a 16-bit integer.
 *
 * @example
 * ```ts
 * emitQ8_KQuantize().length > 0 // true
 * ```
 */
export function emitQ8_KQuantize(): readonly number[] {
	const locals = MULTIPLY_LOCALS.quantize
	const opcodes = WASM_OPCODES
	const simd = WASM_SIMD
	return [
		...emitFloat(0),
		...emitSet(locals.peak),
		...emitFloat(0),
		...emitSet(locals.top),
		...emitGet(locals.source),
		...emitSet(locals.cursor),
		...emitGet(locals.source),
		...emitConstant(1024),
		opcodes.i32Add,
		...emitSet(locals.bound),
		...emitLoop(
			[...emitGet(locals.cursor), ...emitGet(locals.bound), opcodes.i32Eq],
			[
				...emitGet(locals.cursor),
				...emitAccess([opcodes.f32Load], 2, 0),
				...emitSet(locals.value),
				...emitGet(locals.value),
				opcodes.f32Abs,
				...emitGet(locals.peak),
				...emitGet(locals.value),
				opcodes.f32Abs,
				...emitGet(locals.peak),
				opcodes.f32Gt,
				opcodes.select,
				...emitGet(locals.value),
				...emitGet(locals.top),
				...emitGet(locals.value),
				opcodes.f32Abs,
				...emitGet(locals.peak),
				opcodes.f32Gt,
				opcodes.select,
				...emitSet(locals.top),
				...emitSet(locals.peak),
				...emitIncrement(locals.cursor, 4),
			],
		),
		...emitFloat(0),
		...emitFloat(-127),
		...emitGet(locals.top),
		opcodes.f32Div,
		...emitGet(locals.peak),
		...emitFloat(1e-30),
		opcodes.f32Lt,
		opcodes.select,
		...emitSet(locals.inverse),
		...emitGet(locals.scales),
		...emitFloat(0),
		...emitFloat(1),
		...emitGet(locals.inverse),
		opcodes.f32Div,
		...emitGet(locals.peak),
		...emitFloat(1e-30),
		opcodes.f32Lt,
		opcodes.select,
		opcodes.f32Store,
		2,
		0,
		...emitGet(locals.inverse),
		...emitSimd(simd.splat),
		...emitSet(locals.multiplier),
		...[0, 1, 2, 3, 4, 5, 6, 7].flatMap((run) => [
			...emitZero(),
			...emitSet(locals.total),
			...[0, 1].flatMap((half) => [
				...[0, 1, 2, 3].flatMap((part) => [
					...emitVector(emitGet(locals.source), 128 * run + 64 * half + 16 * part),
					...emitGet(locals.multiplier),
					...emitSimd(simd.mul),
					...emitSimd(simd.nearest),
					...emitSimd(simd.truncate),
					...emitWords(127),
					...emitSimd(simd.i32MinS),
					...emitSet(locals.lanes + part),
					...emitGet(locals.total),
					...emitGet(locals.lanes + part),
					...emitSimd(simd.i32Add),
					...emitSet(locals.total),
				]),
				...emitNarrow(32 * run + 16 * half),
			]),
			...emitGet(locals.sums),
			...[0, 1, 2, 3].flatMap((lane) => [
				...emitGet(locals.total),
				...emitSimd(simd.i32Extract),
				lane,
			]),
			opcodes.i32Add,
			opcodes.i32Add,
			opcodes.i32Add,
			...emitAccess([opcodes.i32Store16], 1, 2 * run),
		]),
		...emitIncrement(locals.source, 1024),
		...emitIncrement(locals.quants, 256),
		...emitIncrement(locals.scales, 4),
		...emitIncrement(locals.sums, 16),
	]
}

/**
 * Emits the whole body of an activation quantizer, length-prefixed: `quantize(input, output,
 * columns, count)` writes `count` rows of `columns` single-precision values from `input` as
 * quantized rows from `output`.
 *
 * @remarks
 * Each quantized row takes `columns / elements * activation` bytes: every block's quants, then each
 * block's single-precision scale, then, for `Q8_K`, each block's sums. `block` quantizes one block
 * and steps the pointers past it.
 *
 * @param elements - The values one block quantizes: 32 for `Q8_0`, 256 for `Q8_K`
 * @param activation - The bytes one quantized block takes, as `computeActivationBytes` counts them
 * @param block - The instructions of one block
 *
 * @example
 * ```ts
 * emitQuantize(32, 36, emitQ8_0Quantize()).length > 0 // true
 * ```
 */
export function emitQuantize(
	elements: number,
	activation: number,
	block: readonly number[],
): readonly number[] {
	const locals = MULTIPLY_LOCALS.quantize
	const { i32Mul, i32Add, i32Shl, i32ShrU, i32GeS, end } = WASM_OPCODES
	const declaration = encodeVector([
		[13, WASM_TYPES.i32],
		[6, WASM_TYPES.f32],
		[8, WASM_TYPES.v128],
	])
	const instructions = [
		...emitGet(locals.columns),
		...emitConstant(Math.log2(elements)),
		i32ShrU,
		...emitSet(locals.blocks),
		...emitConstant(0),
		...emitSet(locals.token),
		...emitLoop(
			[...emitGet(locals.token), ...emitGet(locals.count), i32GeS],
			[
				...emitGet(locals.input),
				...emitGet(locals.token),
				...emitGet(locals.columns),
				i32Mul,
				...emitConstant(2),
				i32Shl,
				i32Add,
				...emitSet(locals.source),
				...emitGet(locals.output),
				...emitGet(locals.token),
				...emitGet(locals.blocks),
				i32Mul,
				...emitConstant(activation),
				i32Mul,
				i32Add,
				...emitSet(locals.target),
				...emitGet(locals.target),
				...emitSet(locals.quants),
				...emitGet(locals.target),
				...emitGet(locals.columns),
				i32Add,
				...emitSet(locals.scales),
				...emitGet(locals.scales),
				...emitGet(locals.blocks),
				...emitConstant(2),
				i32Shl,
				i32Add,
				...emitSet(locals.sums),
				...emitConstant(0),
				...emitSet(locals.block),
				...emitLoop(
					[...emitGet(locals.block), ...emitGet(locals.blocks), i32GeS],
					[...block, ...emitIncrement(locals.block, 1)],
				),
				...emitIncrement(locals.token, 1),
			],
		),
		end,
	]
	const body = [...declaration, ...instructions]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits one query-key dot product of the current item and position into the `score` local, scaled.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 *
 * @example
 * ```ts
 * emitDot(true).at(-1) // 27, the score local
 * ```
 */
export function emitDot(strict: boolean): readonly number[] {
	const { sum, key, position, stride, address, lane, width, query, scale, score } = ATTEND_LOCALS
	const { i32Mul, i32Add, i32GeS, f32Mul } = WASM_OPCODES
	return [
		...emitZero(),
		...emitSet(sum),
		...emitGet(key),
		...emitGet(position),
		...emitGet(stride),
		i32Mul,
		i32Add,
		...emitSet(address),
		...emitConstant(0),
		...emitSet(lane),
		...emitLoop(
			[...emitGet(lane), ...emitGet(width), i32GeS],
			[
				...emitMultiplyAdd(
					strict,
					[...emitAddress(query, lane), ...emitLoad()],
					[...emitAddress(address, lane), ...emitLoad()],
					emitGet(sum),
				),
				...emitSet(sum),
				...emitIncrement(lane, 16),
			],
		),
		...emitReduce(sum),
		...emitGet(scale),
		f32Mul,
		...emitSet(score),
	]
}

/**
 * Emits the body of one attention item: its pointers, the peak score, the weighted sum of values
 * written to the output row, and the division by the softmax mass.
 *
 * @param strict - If `true`, multiplies and adds separately and calls the arithmetic exponential; if
 * `false`, uses the relaxed fused form and calls the imported `Math.exp`
 *
 * @example
 * ```ts
 * emitItem(true).length > 0 // true
 * ```
 */
export function emitItem(strict: boolean): readonly number[] {
	const locals = ATTEND_LOCALS
	const opcodes = WASM_OPCODES
	return [
		...emitGet(locals.item),
		...emitGet(locals.heads),
		opcodes.i32DivU,
		...emitSet(locals.token),
		...emitGet(locals.item),
		...emitGet(locals.token),
		...emitGet(locals.heads),
		opcodes.i32Mul,
		opcodes.i32Sub,
		...emitSet(locals.index),
		...emitGet(locals.index),
		...emitGet(locals.ratio),
		opcodes.i32DivU,
		...emitSet(locals.group),
		...emitPointer(locals.queries, locals.projection),
		...emitSet(locals.query),
		...emitPointer(locals.output, locals.dimension),
		...emitSet(locals.target),
		...emitGroupRow(locals.keys),
		...emitSet(locals.key),
		...emitGroupRow(locals.values),
		...emitSet(locals.value),
		...emitGet(locals.past),
		...emitGet(locals.token),
		opcodes.i32Add,
		...emitSet(locals.last),
		opcodes.f32Const,
		...encodeFloat32(Number.NEGATIVE_INFINITY),
		...emitSet(locals.peak),
		...emitConstant(0),
		...emitSet(locals.position),
		...emitLoop(
			[...emitGet(locals.position), ...emitGet(locals.last), opcodes.i32GtS],
			[
				...emitDot(strict),
				...emitGet(locals.peak),
				...emitGet(locals.score),
				opcodes.f32Max,
				...emitSet(locals.peak),
				...emitIncrement(locals.position, 1),
			],
		),
		...emitSweep([...emitAddress(locals.target, locals.lane), ...emitZero(), ...emitStore()]),
		opcodes.f64Const,
		...encodeFloat64(0),
		...emitSet(locals.mass),
		...emitConstant(0),
		...emitSet(locals.position),
		...emitLoop(
			[...emitGet(locals.position), ...emitGet(locals.last), opcodes.i32GtS],
			[...emitPosition(strict), ...emitIncrement(locals.position, 1)],
		),
		...emitGet(locals.mass),
		opcodes.f32DemoteF64,
		...emitSimd(WASM_SIMD.splat),
		...emitSet(locals.splat),
		...emitSweep([
			...emitAddress(locals.target, locals.lane),
			...emitAddress(locals.target, locals.lane),
			...emitLoad(),
			...emitGet(locals.splat),
			...emitSimd(WASM_SIMD.div),
			...emitStore(),
		]),
	]
}

/**
 * Emits the byte address of the current item's head in a row-major activation: `base + ((token *
 * width + index * head) << 2)`.
 *
 * @param base - The local that holds the activation's byte address
 * @param width - The local that holds the activation's row width, in elements
 *
 * @example
 * ```ts
 * emitPointer(ATTEND_LOCALS.queries, ATTEND_LOCALS.projection).at(-1) // 0x6a, i32.add
 * ```
 */
export function emitPointer(base: number, width: number): readonly number[] {
	const { token, index, head } = ATTEND_LOCALS
	const { i32Mul, i32Add, i32Shl } = WASM_OPCODES
	return [
		...emitGet(base),
		...emitGet(token),
		...emitGet(width),
		i32Mul,
		...emitGet(index),
		...emitGet(head),
		i32Mul,
		i32Add,
		...emitConstant(2),
		i32Shl,
		i32Add,
	]
}

/**
 * Emits the byte address of the current item's key-value group within the first cache row: `base +
 * ((group * head) << 2)`.
 *
 * @example
 * ```ts
 * emitGroupRow(ATTEND_LOCALS.keys).at(-1) // 0x6a, i32.add
 * ```
 */
export function emitGroupRow(base: number): readonly number[] {
	const { group, head } = ATTEND_LOCALS
	const { i32Mul, i32Add, i32Shl } = WASM_OPCODES
	return [
		...emitGet(base),
		...emitGet(group),
		...emitGet(head),
		i32Mul,
		...emitConstant(2),
		i32Shl,
		i32Add,
	]
}

/**
 * Emits a loop that runs a body once per four lanes of the current head, with the `lane` local
 * holding the byte offset from 0 up to the head's width.
 *
 * @example
 * ```ts
 * emitSweep([]).slice(0, 2) // [0x41, 0], the lane's reset
 * ```
 */
export function emitSweep(body: readonly number[]): readonly number[] {
	const { lane, width } = ATTEND_LOCALS
	return [
		...emitConstant(0),
		...emitSet(lane),
		...emitLoop(
			[...emitGet(lane), ...emitGet(width), WASM_OPCODES.i32GeS],
			[...body, ...emitIncrement(lane, 16)],
		),
	]
}

/**
 * Emits one position's step of the attention sum: its score, its softmax weight, the weight added
 * to the mass, and the weighted value row added to the output row.
 *
 * @param strict - If `true`, multiplies and adds separately and calls the arithmetic exponential; if
 * `false`, uses the relaxed fused form and calls the imported `Math.exp`
 *
 * @example
 * ```ts
 * emitPosition(true).length > 0 // true
 * ```
 */
export function emitPosition(strict: boolean): readonly number[] {
	const locals = ATTEND_LOCALS
	const opcodes = WASM_OPCODES
	return [
		...emitDot(strict),
		...emitGet(locals.score),
		opcodes.f64PromoteF32,
		...emitGet(locals.peak),
		opcodes.f64PromoteF32,
		opcodes.f64Sub,
		opcodes.call,
		strict ? 2 : 0,
		...emitSet(locals.weight),
		...emitGet(locals.mass),
		...emitGet(locals.weight),
		opcodes.f64Add,
		...emitSet(locals.mass),
		...emitGet(locals.weight),
		opcodes.f32DemoteF64,
		...emitSimd(WASM_SIMD.splat),
		...emitSet(locals.splat),
		...emitGet(locals.value),
		...emitGet(locals.position),
		...emitGet(locals.stride),
		opcodes.i32Mul,
		opcodes.i32Add,
		...emitSet(locals.address),
		...emitSweep([
			...emitAddress(locals.target, locals.lane),
			...emitMultiplyAdd(
				strict,
				emitGet(locals.splat),
				[...emitAddress(locals.address, locals.lane), ...emitLoad()],
				[...emitAddress(locals.target, locals.lane), ...emitLoad()],
			),
			...emitStore(),
		]),
	]
}

/**
 * Emits the whole body of the kernel's `attend` function, length-prefixed.
 *
 * @remarks
 * The function computes causal grouped-query attention for items `[start, end)`, where an item is
 * `token * heads + index`. Each item's query head reads its key-value group `index / ratio` at
 * positions 0 to `past + token`, takes the peak of the scaled `f32` scores, then sums the values
 * weighted by the exponential of each score less the peak, in `f64`, and divides the output row by
 * that mass. It recomputes each score rather than storing it, so it needs no scratch memory. The
 * head width must be a multiple of 4.
 *
 * @param strict - If `true`, multiplies and adds separately and calls the arithmetic exponential; if
 * `false`, uses the relaxed fused form and calls the imported `Math.exp`
 *
 * @example
 * ```ts
 * emitAttend(true).length > 0 // true
 * ```
 */
export function emitAttend(strict: boolean): readonly number[] {
	const locals = ATTEND_LOCALS
	const opcodes = WASM_OPCODES
	const declarations = encodeVector([
		[14, WASM_TYPES.i32],
		[3, WASM_TYPES.f32],
		[2, WASM_TYPES.f64],
		[2, WASM_TYPES.v128],
	])
	const prologue = [
		...emitGet(locals.head),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.width),
		...emitGet(locals.span),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.stride),
		opcodes.f64Const,
		...encodeFloat64(1),
		...emitGet(locals.head),
		opcodes.f64ConvertI32U,
		opcodes.f64Sqrt,
		opcodes.f64Div,
		opcodes.f32DemoteF64,
		...emitSet(locals.scale),
		...emitGet(locals.start),
		...emitSet(locals.item),
	]
	const items = emitLoop(
		[...emitGet(locals.item), ...emitGet(locals.end), opcodes.i32GeS],
		[...emitItem(strict), ...emitIncrement(locals.item, 1)],
	)
	const body = [...declarations, ...prologue, ...items, opcodes.end]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits a loop that runs a body once per window position, with the `position` local from 0 to the
 * `last` local.
 *
 * @example
 * ```ts
 * emitPositions([]).slice(0, 2) // [0x41, 0], the position's reset
 * ```
 */
export function emitPositions(body: readonly number[]): readonly number[] {
	const { position, last } = ATTEND_LOCALS
	return [
		...emitConstant(0),
		...emitSet(position),
		...emitLoop(
			[...emitGet(position), ...emitGet(last), WASM_OPCODES.i32GtS],
			[...body, ...emitIncrement(position, 1)],
		),
	]
}

/**
 * Emits one patch's step of a vision tile: when the tile holds that patch, the `query` and `target`
 * locals pointed at its query and output rows of the item's head, then the body.
 *
 * @param member - The patch's position in the tile, from 0 below `ATTEND_TILE`
 * @param body - The instructions to run for that patch
 *
 * @example
 * ```ts
 * emitMember(0, []).at(-1) // 0x0b, the end of the patch's guard
 * ```
 */
export function emitMember(member: number, body: readonly number[]): readonly number[] {
	const { query, target, projection, dimension } = ATTEND_LOCALS
	const { size, first, row } = TILE_LOCALS
	const { i32Add, i32Mul, i32GtS, end } = WASM_OPCODES
	return [
		...emitGet(size),
		...emitConstant(member),
		i32GtS,
		WASM_OPCODES.if,
		WASM_TYPES.empty,
		...emitGet(first),
		...emitGet(projection),
		...emitConstant(member * 4),
		i32Mul,
		i32Add,
		...emitSet(query),
		...emitGet(row),
		...emitGet(dimension),
		...emitConstant(member * 4),
		i32Mul,
		i32Add,
		...emitSet(target),
		...body,
		end,
	]
}

/**
 * Emits the body of one vision tile item: one head over every patch of the tile, each patch's
 * arithmetic in `emitItem`'s order.
 *
 * @remarks
 * An item is a tile of `ATTEND_TILE` patches of the run, counted from the run's first patch, times
 * the heads plus a head; the run's last tile holds the patches that remain. For each of the tile's
 * patches, element for element, it takes the
 * peak of the scaled scores over positions 0 to `past`, zeroes the output row, adds each position's
 * weight to the mass and its weighted value row to the output row in position order, then divides
 * the output row by the mass, as `emitItem` does for one patch. The loop nest differs: each position
 * runs every patch of the tile before the next position, so one key row and one value row serve the
 * whole tile. Each patch's peak and mass stay in its own local between steps.
 *
 * @param strict - If `true`, multiplies and adds separately and calls the arithmetic exponential; if
 * `false`, uses the relaxed fused form and calls the imported `Math.exp`
 *
 * @example
 * ```ts
 * emitTileItem(true).length > 0 // true
 * ```
 */
export function emitTileItem(strict: boolean): readonly number[] {
	const locals = ATTEND_LOCALS
	const { count, size, first, row, peaks, masses } = TILE_LOCALS
	const opcodes = WASM_OPCODES
	const members = Array.from({ length: ATTEND_TILE }, (_, member) => member)
	return [
		...emitGet(locals.item),
		...emitGet(locals.heads),
		opcodes.i32DivU,
		...emitSet(locals.token),
		...emitGet(locals.item),
		...emitGet(locals.token),
		...emitGet(locals.heads),
		opcodes.i32Mul,
		opcodes.i32Sub,
		...emitSet(locals.index),
		...emitGet(locals.index),
		...emitSet(locals.group),
		...emitGet(locals.token),
		...emitConstant(ATTEND_TILE),
		opcodes.i32Mul,
		...emitSet(locals.token),
		...emitGet(count),
		...emitGet(locals.token),
		opcodes.i32Sub,
		...emitSet(size),
		...emitPointer(locals.queries, locals.projection),
		...emitSet(first),
		...emitPointer(locals.output, locals.dimension),
		...emitSet(row),
		...emitGroupRow(locals.keys),
		...emitSet(locals.key),
		...emitGroupRow(locals.values),
		...emitSet(locals.value),
		...emitGet(locals.past),
		...emitSet(locals.last),
		...members.flatMap((member) => [
			opcodes.f32Const,
			...encodeFloat32(Number.NEGATIVE_INFINITY),
			...emitSet(peaks + member),
		]),
		...emitPositions(
			members.flatMap((member) =>
				emitMember(member, [
					...emitDot(strict),
					...emitGet(peaks + member),
					...emitGet(locals.score),
					opcodes.f32Max,
					...emitSet(peaks + member),
				]),
			),
		),
		...members.flatMap((member) =>
			emitMember(member, [
				...emitSweep([...emitAddress(locals.target, locals.lane), ...emitZero(), ...emitStore()]),
				opcodes.f64Const,
				...encodeFloat64(0),
				...emitSet(masses + member),
			]),
		),
		...emitPositions(
			members.flatMap((member) =>
				emitMember(member, [
					...emitGet(peaks + member),
					...emitSet(locals.peak),
					...emitGet(masses + member),
					...emitSet(locals.mass),
					...emitPosition(strict),
					...emitGet(locals.mass),
					...emitSet(masses + member),
				]),
			),
		),
		...members.flatMap((member) =>
			emitMember(member, [
				...emitGet(masses + member),
				opcodes.f32DemoteF64,
				...emitSimd(WASM_SIMD.splat),
				...emitSet(locals.splat),
				...emitSweep([
					...emitAddress(locals.target, locals.lane),
					...emitAddress(locals.target, locals.lane),
					...emitLoad(),
					...emitGet(locals.splat),
					...emitSimd(WASM_SIMD.div),
					...emitStore(),
				]),
			]),
		),
	]
}

/**
 * Emits the whole body of the kernel's `attendTile` function, length-prefixed.
 *
 * @remarks
 * The function runs a vision run: `count` patches from the one whose fused row `queries` addresses,
 * in tiles of `ATTEND_TILE`, each patch attending every patch at positions 0 to `past`, over items
 * `[start, end)`, where an item is a tile times the heads plus a head, so a run of
 * `Math.ceil(count / ATTEND_TILE)` tiles holds that many times the heads in items. Each patch's
 * output elements take the bits `emitAttend`'s body writes for that patch alone, and each key row
 * and value row is read once per position for a whole tile, as `emitTileItem` states. `TILE_LOCALS` places its parameters and locals. The head width must be a multiple of 4.
 *
 * @param strict - If `true`, multiplies and adds separately and calls the arithmetic exponential; if
 * `false`, uses the relaxed fused form and calls the imported `Math.exp`
 *
 * @example
 * ```ts
 * emitAttendTile(true).length > 0 // true
 * ```
 */
export function emitAttendTile(strict: boolean): readonly number[] {
	const locals = ATTEND_LOCALS
	const opcodes = WASM_OPCODES
	const declarations = encodeVector([
		[14, WASM_TYPES.i32],
		[3, WASM_TYPES.f32],
		[2, WASM_TYPES.f64],
		[2, WASM_TYPES.v128],
		[2, WASM_TYPES.i32],
		[ATTEND_TILE, WASM_TYPES.f32],
		[ATTEND_TILE, WASM_TYPES.f64],
		[1, WASM_TYPES.i32],
	])
	const prologue = [
		...emitGet(locals.head),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.width),
		...emitGet(locals.span),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.stride),
		opcodes.f64Const,
		...encodeFloat64(1),
		...emitGet(locals.head),
		opcodes.f64ConvertI32U,
		opcodes.f64Sqrt,
		opcodes.f64Div,
		opcodes.f32DemoteF64,
		...emitSet(locals.scale),
		...emitGet(locals.start),
		...emitSet(locals.item),
	]
	const items = emitLoop(
		[...emitGet(locals.item), ...emitGet(locals.end), opcodes.i32GeS],
		[...emitTileItem(strict), ...emitIncrement(locals.item, 1)],
	)
	const body = [...declarations, ...prologue, ...items, opcodes.end]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits the exact power of two whose `i32` exponent the given instructions leave on the stack, as
 * an `f64`.
 *
 * @remarks
 * It builds the bits `(exponent + 1023) << 52`, which hold the power exactly for every exponent from
 * -1022 to 1023.
 *
 * @example
 * ```ts
 * emitPower(emitConstant(0)).at(-1) // 0xbf, f64.reinterpret_i64
 * ```
 */
export function emitPower(exponent: readonly number[]): readonly number[] {
	const { i32Add, i64ExtendI32S, i64Const, i64Shl, f64ReinterpretI64 } = WASM_OPCODES
	return [
		...exponent,
		...emitConstant(EXPONENTIAL_LARGEST),
		i32Add,
		i64ExtendI32S,
		i64Const,
		...encodeSigned(52),
		i64Shl,
		f64ReinterpretI64,
	]
}

/**
 * Emits the whole body of the kernel's `exponentiate` function, length-prefixed: the arithmetic
 * exponential `exponentiate` computes, operation for operation.
 *
 * @example
 * ```ts
 * emitExponentiate().length > 0 // true
 * ```
 */
export function emitExponentiate(): readonly number[] {
	const { value, whole, rest, polynomial, exponent } = EXPONENTIAL_LOCALS
	const opcodes = WASM_OPCODES
	const { empty } = WASM_TYPES
	const declarations = encodeVector([
		[3, WASM_TYPES.f64],
		[1, WASM_TYPES.i32],
	])
	const degree = EXPONENTIAL_TAYLOR.length - 1
	const horner = EXPONENTIAL_TAYLOR.slice(0, degree)
		.toReversed()
		.flatMap((coefficient) => [
			...emitGet(rest),
			opcodes.f64Mul,
			...emitFloat64(coefficient),
			opcodes.f64Add,
		])
	const code = [
		...emitGet(value),
		...emitGet(value),
		opcodes.f64Ne,
		opcodes.if,
		empty,
		...emitGet(value),
		opcodes.return,
		opcodes.end,
		...emitGet(value),
		...emitFloat64(EXPONENTIAL_OVERFLOW),
		opcodes.f64Gt,
		opcodes.if,
		empty,
		...emitFloat64(Number.POSITIVE_INFINITY),
		opcodes.return,
		opcodes.end,
		...emitGet(value),
		...emitFloat64(EXPONENTIAL_UNDERFLOW),
		opcodes.f64Lt,
		opcodes.if,
		empty,
		...emitFloat64(0),
		opcodes.return,
		opcodes.end,
		...emitGet(value),
		...emitFloat64(EXPONENTIAL_LOG2E),
		opcodes.f64Mul,
		...emitFloat64(0.5),
		opcodes.f64Add,
		opcodes.f64Floor,
		...emitSet(whole),
		...emitGet(value),
		...emitGet(whole),
		...emitFloat64(EXPONENTIAL_LN2_HIGH),
		opcodes.f64Mul,
		opcodes.f64Sub,
		...emitGet(whole),
		...emitFloat64(EXPONENTIAL_LN2_LOW),
		opcodes.f64Mul,
		opcodes.f64Sub,
		...emitSet(rest),
		...emitFloat64(EXPONENTIAL_TAYLOR[degree] ?? Number.NaN),
		...horner,
		...emitSet(polynomial),
		...emitGet(whole),
		opcodes.i32TruncF64S,
		...emitSet(exponent),
		...emitGet(exponent),
		...emitConstant(EXPONENTIAL_LARGEST),
		opcodes.i32GtS,
		opcodes.if,
		empty,
		...emitGet(polynomial),
		...emitFloat64(2),
		opcodes.f64Mul,
		...emitPower(emitConstant(EXPONENTIAL_LARGEST)),
		opcodes.f64Mul,
		opcodes.return,
		opcodes.end,
		...emitGet(exponent),
		...emitConstant(EXPONENTIAL_SMALLEST),
		opcodes.i32LtS,
		opcodes.if,
		empty,
		...emitGet(polynomial),
		...emitPower(emitOffset(exponent, EXPONENTIAL_RESCUE)),
		opcodes.f64Mul,
		...emitPower(emitConstant(-EXPONENTIAL_RESCUE)),
		opcodes.f64Mul,
		opcodes.return,
		opcodes.end,
		...emitGet(polynomial),
		...emitPower(emitGet(exponent)),
		opcodes.f64Mul,
	]
	const body = [...declarations, ...code, opcodes.end]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits `f64.const` of one number.
 *
 * @example
 * ```ts
 * emitFloat64(1) // [0x44, 0, 0, 0, 0, 0, 0, 0xf0, 0x3f]
 * ```
 */
export function emitFloat64(value: number): readonly number[] {
	return [WASM_OPCODES.f64Const, ...encodeFloat64(value)]
}

/**
 * Emits the whole body of the kernel's `gate` function, length-prefixed.
 *
 * @remarks
 * The function computes the SwiGLU gate for items `[start, end)`, where an item is `token * width +
 * lane`. It reads the gate value at element `item + token * width` of the input rows and the up
 * value `width` elements after it, and stores `gate / (1 + exp(-gate)) * up` at element `item` of
 * the output rows. It promotes both values to `f64`, negates the gate, calls the exponential, adds
 * 1, divides, multiplies by the up value, and demotes the product to `f32`: the operations
 * `gateRows` performs, in the same order, so both write the same bits.
 *
 * @param strict - If `true`, calls the arithmetic exponential; if `false`, the imported `Math.exp`
 *
 * @example
 * ```ts
 * emitGate(true).length > 0 // true
 * ```
 */
export function emitGate(strict: boolean): readonly number[] {
	const locals = GATE_LOCALS
	const opcodes = WASM_OPCODES
	const declarations = encodeVector([
		[4, WASM_TYPES.i32],
		[1, WASM_TYPES.f64],
	])
	const prologue = [
		...emitGet(locals.width),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.stride),
		...emitGet(locals.start),
		...emitSet(locals.item),
	]
	const body = [
		...emitGet(locals.item),
		...emitGet(locals.width),
		opcodes.i32DivU,
		...emitSet(locals.token),
		...emitGet(locals.input),
		...emitGet(locals.item),
		...emitGet(locals.token),
		...emitGet(locals.width),
		opcodes.i32Mul,
		opcodes.i32Add,
		...emitConstant(2),
		opcodes.i32Shl,
		opcodes.i32Add,
		...emitSet(locals.address),
		...emitGet(locals.address),
		opcodes.f32Load,
		2,
		0,
		opcodes.f64PromoteF32,
		...emitSet(locals.value),
		...emitGet(locals.output),
		...emitGet(locals.item),
		...emitConstant(2),
		opcodes.i32Shl,
		opcodes.i32Add,
		...emitGet(locals.value),
		...emitFloat64(1),
		...emitGet(locals.value),
		opcodes.f64Neg,
		opcodes.call,
		strict ? 2 : 0,
		opcodes.f64Add,
		opcodes.f64Div,
		...emitAddress(locals.address, locals.stride),
		opcodes.f32Load,
		2,
		0,
		opcodes.f64PromoteF32,
		opcodes.f64Mul,
		opcodes.f32DemoteF64,
		opcodes.f32Store,
		2,
		0,
		...emitIncrement(locals.item, 1),
	]
	const items = emitLoop([...emitGet(locals.item), ...emitGet(locals.end), opcodes.i32GeS], body)
	const code = [...declarations, ...prologue, ...items, opcodes.end]
	return [...encodeUnsigned(code.length), ...code]
}

/**
 * Emits the whole body of the kernel's `convolve` function, length-prefixed.
 *
 * @remarks
 * The function runs a delta block's causal convolution over channels `[start, end)`, in place: the
 * operations `convolveRows` performs, in the same order, so both write the same bits. Each channel
 * promotes its four taps and the three inputs its window carries to `f64`; at each row it sums the
 * taps times the carried inputs and its own input, the oldest first, divides the sum by 1 plus the
 * exponential of its negation, and stores the quotient demoted to `f32` over the input. It then
 * stores the three inputs it carries back into the window. It holds no SIMD instruction.
 *
 * @param strict - If `true`, calls the arithmetic exponential; if `false`, the imported `Math.exp`
 *
 * @example
 * ```ts
 * emitConvolve(true).length > 0 // true
 * ```
 */
export function emitConvolve(strict: boolean): readonly number[] {
	const locals = CONVOLVE_LOCALS
	const opcodes = WASM_OPCODES
	const declarations = encodeVector([
		[7, WASM_TYPES.i32],
		[9, WASM_TYPES.f64],
	])
	const carried: ReadonlyArray<readonly [address: readonly number[], local: number]> = [
		[emitGet(locals.cache), locals.first],
		[emitAddress(locals.cache, locals.span), locals.second],
		[
			[...emitAddress(locals.cache, locals.span), ...emitGet(locals.span), opcodes.i32Add],
			locals.third,
		],
	]
	const taps = [locals.oldest, locals.older, locals.old, locals.own].flatMap((local, index) => [
		...emitGet(locals.weights),
		...emitAccess([opcodes.f32Load], 2, 4 * index),
		opcodes.f64PromoteF32,
		...emitSet(local),
	])
	const prologue = [
		...emitGet(locals.stride),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.pitch),
		...emitGet(locals.channels),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.span),
		...emitGet(locals.start),
		...emitSet(locals.channel),
	]
	const step = [
		...emitGet(locals.address),
		opcodes.f32Load,
		2,
		0,
		opcodes.f64PromoteF32,
		...emitSet(locals.input),
		...emitGet(locals.oldest),
		...emitGet(locals.first),
		opcodes.f64Mul,
		...emitGet(locals.older),
		...emitGet(locals.second),
		opcodes.f64Mul,
		opcodes.f64Add,
		...emitGet(locals.old),
		...emitGet(locals.third),
		opcodes.f64Mul,
		opcodes.f64Add,
		...emitGet(locals.own),
		...emitGet(locals.input),
		opcodes.f64Mul,
		opcodes.f64Add,
		...emitSet(locals.sum),
		...emitGet(locals.address),
		...emitGet(locals.sum),
		...emitFloat64(1),
		...emitGet(locals.sum),
		opcodes.f64Neg,
		opcodes.call,
		strict ? 2 : 0,
		opcodes.f64Add,
		opcodes.f64Div,
		opcodes.f32DemoteF64,
		opcodes.f32Store,
		2,
		0,
		...emitGet(locals.second),
		...emitSet(locals.first),
		...emitGet(locals.third),
		...emitSet(locals.second),
		...emitGet(locals.input),
		...emitSet(locals.third),
		...emitAddress(locals.address, locals.pitch),
		...emitSet(locals.address),
		...emitIncrement(locals.token, 1),
	]
	const channel = [
		...emitGet(locals.taps),
		...emitGet(locals.channel),
		...emitConstant(4),
		opcodes.i32Shl,
		opcodes.i32Add,
		...emitSet(locals.weights),
		...taps,
		...emitGet(locals.window),
		...emitGet(locals.channel),
		...emitConstant(2),
		opcodes.i32Shl,
		opcodes.i32Add,
		...emitSet(locals.cache),
		...carried.flatMap(([address, local]) => [
			...address,
			opcodes.f32Load,
			2,
			0,
			opcodes.f64PromoteF32,
			...emitSet(local),
		]),
		...emitGet(locals.rows),
		...emitGet(locals.channel),
		...emitConstant(2),
		opcodes.i32Shl,
		opcodes.i32Add,
		...emitSet(locals.address),
		...emitConstant(0),
		...emitSet(locals.token),
		...emitLoop([...emitGet(locals.token), ...emitGet(locals.count), opcodes.i32GeS], step),
		...carried.flatMap(([address, local]) => [
			...address,
			...emitGet(local),
			opcodes.f32DemoteF64,
			opcodes.f32Store,
			2,
			0,
		]),
		...emitIncrement(locals.channel, 1),
	]
	const channels = emitLoop(
		[...emitGet(locals.channel), ...emitGet(locals.end), opcodes.i32GeS],
		channel,
	)
	const code = [...declarations, ...prologue, ...channels, opcodes.end]
	return [...encodeUnsigned(code.length), ...code]
}

/**
 * Emits the first pass of the kernel's `recur` over one matrix row: each four elements multiplied by
 * the decay factor and stored, and the row's dot product with the key head summed into the `sum`
 * local's four lanes.
 *
 * @remarks
 * Every product and sum is a separate `f32x4` multiply and add, as `decayLine` rounds them, so lane
 * `k % 4` sums column `k` in ascending order.
 *
 * @example
 * ```ts
 * emitDecayLine().length > 0 // true
 * ```
 */
export function emitDecayLine(): readonly number[] {
	const { sum, splat, column, width, cell, key, element, decay } = RECUR_LOCALS
	return [
		...emitZero(),
		...emitSet(sum),
		...emitGet(decay),
		...emitSimd(WASM_SIMD.splat),
		...emitSet(splat),
		...emitConstant(0),
		...emitSet(column),
		...emitLoop(
			[...emitGet(column), ...emitGet(width), WASM_OPCODES.i32GeS],
			[
				...emitAddress(cell, column),
				...emitLoad(),
				...emitGet(splat),
				...emitSimd(WASM_SIMD.mul),
				...emitSet(element),
				...emitAddress(cell, column),
				...emitGet(element),
				...emitStore(),
				...emitMultiplyAdd(
					true,
					emitGet(element),
					[...emitAddress(key, column), ...emitLoad()],
					emitGet(sum),
				),
				...emitSet(sum),
				...emitIncrement(column, 16),
			],
		),
	]
}

/**
 * Emits the second pass of the kernel's `recur` over one matrix row: the correction times the key
 * head added to each four elements and stored, and the row's dot product with the query head summed
 * into the `sum` local's four lanes.
 *
 * @remarks
 * Every product and sum is a separate `f32x4` multiply and add, as `correctLine` rounds them, so lane
 * `k % 4` sums column `k` in ascending order.
 *
 * @example
 * ```ts
 * emitCorrectLine().length > 0 // true
 * ```
 */
export function emitCorrectLine(): readonly number[] {
	const { sum, splat, column, width, cell, key, query, element, change } = RECUR_LOCALS
	return [
		...emitZero(),
		...emitSet(sum),
		...emitGet(change),
		...emitSimd(WASM_SIMD.splat),
		...emitSet(splat),
		...emitConstant(0),
		...emitSet(column),
		...emitLoop(
			[...emitGet(column), ...emitGet(width), WASM_OPCODES.i32GeS],
			[
				...emitMultiplyAdd(
					true,
					emitGet(splat),
					[...emitAddress(key, column), ...emitLoad()],
					[...emitAddress(cell, column), ...emitLoad()],
				),
				...emitSet(element),
				...emitAddress(cell, column),
				...emitGet(element),
				...emitStore(),
				...emitMultiplyAdd(
					true,
					emitGet(element),
					[...emitAddress(query, column), ...emitLoad()],
					emitGet(sum),
				),
				...emitSet(sum),
				...emitIncrement(column, 16),
			],
		),
	]
}

/**
 * Emits the whole body of the kernel's `recur` function, length-prefixed.
 *
 * @remarks
 * The function runs the gated delta rule over value heads `[start, end)`: the operations
 * `recurRows` performs, in the same order, so both write the same bits. Value head `j` reads key
 * head `j % keys` and runs every token in order; at each token it reads its beta and decay factor
 * from the projection row, then runs each matrix row's two passes, `emitDecayLine` and
 * `emitCorrectLine`, and stores the second dot product times `1 / √head` in `f32`. Every product and
 * sum is rounded to `f32`, and the module carries this one body for both modes, with no relaxed
 * instruction. The head width must be a multiple of 4.
 *
 * @example
 * ```ts
 * emitRecur().length > 0 // true
 * ```
 */
export function emitRecur(): readonly number[] {
	const locals = RECUR_LOCALS
	const opcodes = WASM_OPCODES
	const declarations = encodeVector([
		[15, WASM_TYPES.i32],
		[4, WASM_TYPES.f32],
		[3, WASM_TYPES.v128],
	])
	const prologue = [
		...emitGet(locals.head),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.width),
		...emitGet(locals.stride),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.pitch),
		...emitGet(locals.keys),
		...emitGet(locals.values),
		opcodes.i32Add,
		...emitGet(locals.head),
		opcodes.i32Mul,
		...emitConstant(3),
		opcodes.i32Shl,
		...emitSet(locals.extras),
		...emitFloat64(1),
		...emitGet(locals.head),
		opcodes.f64ConvertI32U,
		opcodes.f64Sqrt,
		opcodes.f64Div,
		opcodes.f32DemoteF64,
		...emitSet(locals.scale),
		...emitGet(locals.start),
		...emitSet(locals.index),
	]
	const line = [
		...emitDecayLine(),
		...emitAddress(locals.value, locals.line),
		opcodes.f32Load,
		2,
		0,
		...emitReduce(locals.sum),
		opcodes.f32Sub,
		...emitGet(locals.beta),
		opcodes.f32Mul,
		...emitSet(locals.change),
		...emitCorrectLine(),
		...emitAddress(locals.target, locals.line),
		...emitReduce(locals.sum),
		...emitGet(locals.scale),
		opcodes.f32Mul,
		opcodes.f32Store,
		2,
		0,
		...emitAddress(locals.cell, locals.width),
		...emitSet(locals.cell),
		...emitIncrement(locals.line, 4),
	]
	const token = [
		...emitGet(locals.rows),
		...emitGet(locals.token),
		...emitGet(locals.pitch),
		opcodes.i32Mul,
		opcodes.i32Add,
		...emitSet(locals.row),
		...emitAddress(locals.row, locals.lane),
		...emitSet(locals.query),
		...emitGet(locals.query),
		...emitGet(locals.keys),
		...emitGet(locals.head),
		opcodes.i32Mul,
		...emitConstant(2),
		opcodes.i32Shl,
		opcodes.i32Add,
		...emitSet(locals.key),
		...emitGet(locals.row),
		...emitGet(locals.keys),
		...emitConstant(1),
		opcodes.i32Shl,
		...emitGet(locals.index),
		opcodes.i32Add,
		...emitGet(locals.head),
		opcodes.i32Mul,
		...emitConstant(2),
		opcodes.i32Shl,
		opcodes.i32Add,
		...emitSet(locals.value),
		...emitAddress(locals.row, locals.extras),
		...emitGet(locals.index),
		...emitConstant(2),
		opcodes.i32Shl,
		opcodes.i32Add,
		opcodes.f32Load,
		2,
		0,
		...emitSet(locals.beta),
		...emitAddress(locals.row, locals.extras),
		...emitGet(locals.values),
		...emitGet(locals.index),
		opcodes.i32Add,
		...emitConstant(2),
		opcodes.i32Shl,
		opcodes.i32Add,
		opcodes.f32Load,
		2,
		0,
		...emitSet(locals.decay),
		...emitGet(locals.output),
		...emitGet(locals.token),
		...emitGet(locals.spacing),
		opcodes.i32Mul,
		...emitGet(locals.index),
		...emitGet(locals.head),
		opcodes.i32Mul,
		opcodes.i32Add,
		...emitConstant(2),
		opcodes.i32Shl,
		opcodes.i32Add,
		...emitSet(locals.target),
		...emitGet(locals.cells),
		...emitSet(locals.cell),
		...emitConstant(0),
		...emitSet(locals.line),
		...emitLoop([...emitGet(locals.line), ...emitGet(locals.width), opcodes.i32GeS], line),
		...emitIncrement(locals.token, 1),
	]
	const head = [
		...emitGet(locals.index),
		...emitGet(locals.keys),
		opcodes.i32RemU,
		...emitGet(locals.head),
		opcodes.i32Mul,
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.lane),
		...emitGet(locals.matrix),
		...emitGet(locals.index),
		...emitGet(locals.head),
		opcodes.i32Mul,
		...emitGet(locals.head),
		opcodes.i32Mul,
		...emitConstant(2),
		opcodes.i32Shl,
		opcodes.i32Add,
		...emitSet(locals.cells),
		...emitConstant(0),
		...emitSet(locals.token),
		...emitLoop([...emitGet(locals.token), ...emitGet(locals.count), opcodes.i32GeS], token),
		...emitIncrement(locals.index, 1),
	]
	const heads = emitLoop([...emitGet(locals.index), ...emitGet(locals.end), opcodes.i32GeS], head)
	const code = [...declarations, ...prologue, ...heads, opcodes.end]
	return [...encodeUnsigned(code.length), ...code]
}

/**
 * Builds the bytes of the kernel module, whose `multiply`, `attend`, `gate`, `convolve`, `recur`,
 * and `exponentiate` exports run over the memory the module imports.
 *
 * @remarks
 * The module imports the memory as `env.memory`. `multiply(weights, input, output, rows, columns,
 * count, stride, start, end)`, `attend(queries, keys, values, output, past, heads, ratio, head,
 * projection, span, dimension, start, end)`, and `gate(input, output, width, start, end)` take byte
 * addresses into the memory and run one share; `buildMultiplyArguments`, `buildAttendArguments`, and
 * `buildGateArguments` resolve every argument but the share. `multiply` reads `F32` weights, and
 * `multiplyBF16` takes its parameters, reads BF16 weights widened as they load, and returns the bits
 * `multiply` returns over the widened weights in the same build. `multiplyQ5_0`, `multiplyQ8_0`, `multiplyQ4_K`, and `multiplyQ6_K` take `multiply`'s parameters
 * and read weights stored as the blocks of the format their name ends with, against activation rows
 * that `quantizeQ8_0(input, output, columns, count)` or `quantizeQ8_K` wrote, as `ACTIVATION_FORMATS`
 * pairs them. `convolve(rows, window, taps, count, channels, stride, start, end)` and `recur(rows,
 * matrix, output, count, keys, values, head, stride, spacing, start, end)` run a share of a delta
 * block's channels and of its value heads over `buildConvolveArguments`' and `buildRecurArguments`'
 * values, to the bits of `convolveRows` and `recurRows`. `attendTile(queries, keys, values, output,
 * past, heads, count, head, projection, span, dimension, start, end)` runs a share of one vision
 * tile's heads over `buildVisionTileArguments`' values, to the bits `attend` writes over each of the
 * tile's patches in the same build. The block multiplies, the quantizers, the
 * convolution, and the delta rule hold no relaxed instruction in either build, and the delta rule
 * is one body in both. The strict build uses no relaxed operation and exports its own arithmetic
 * `exponentiate`, which matches `exponentiate` bit for bit, and its `gate` and `convolve` call it.
 * The fast build's `multiply` and `multiplyBF16` use
 * `f32x4.relaxed_madd`; it imports `env.exp`, which every caller supplies as `Math.exp`, and exports
 * that import as `exponentiate`. A shared build imports a shared memory with a maximum of
 * `KERNEL_PAGES`; a private build imports an unshared memory of any size. No toolchain runs:
 * TypeScript writes every byte.
 *
 * @param strict - If `true`, builds the strict mode; if `false`, the fast mode
 * @param shared - If `true`, imports a shared memory; if `false`, an unshared one
 * @returns The module's bytes, which `WebAssembly.validate` accepts on a host with SIMD, and for the
 * fast mode relaxed SIMD
 *
 * @example
 * ```ts
 * WebAssembly.validate(buildKernel(true, false)) // true
 * ```
 */
/**
 * Emits a 2x4 register-blocked `F32` or `BF16` matrix multiply for fast mode (`strict === false`).
 *
 * @param bfloat - If `true`, loads `BF16` weights and widens them; if `false`, loads `F32` weights
 * @returns The length-prefixed WebAssembly function body
 *
 * @example
 * ```ts
 * emitFastMultiply(false).length > 0 // true
 * ```
 */
export function emitFastMultiply(bfloat: boolean): readonly number[] {
	// Uses 2x4 register tiling (8 accumulators) to stay within x86-64's 16 XMM registers without
	// the register spills measured with 4x8 tiling on BF16.
	const op = WASM_OPCODES
	const simd = WASM_SIMD
	const weights = 0
	const input = 1
	const output = 2
	const columns = 4
	const count = 5
	const stride = 6
	const start = 7
	const end = 8
	const pitch = 9
	const span = 10
	const limit = 11
	const tile = 12
	const stop = 13
	const row = 14
	const token = 15
	const col = 16
	const bandBase = 17
	const groupBase = 21
	const weightBase = 29
	const val = 33
	const sumBase = 34
	const locals = encodeVector([
		[20, WASM_TYPES.i32],
		[37, WASM_TYPES.v128],
	])
	const bandLoops = (
		[
			[2, [4, 1]],
			[1, [4, 1]],
		] as const
	).flatMap(([height, widths]) => {
		const bands = Array.from({ length: height }, (_, index) => index)
		const bandPointers = bands.flatMap((band) => [
			...emitGet(weights),
			...emitOffset(row, band),
			...emitGet(pitch),
			op.i32Mul,
			op.i32Add,
			...emitSet(bandBase + band),
		])
		const groupLoops = widths.flatMap((width) => {
			const groups = Array.from({ length: width }, (_, index) => index)
			const pointers = groups.flatMap((group) => [
				...emitGet(input),
				...emitOffset(token, group),
				...emitGet(span),
				op.i32Mul,
				op.i32Add,
				...emitSet(groupBase + group),
			])
			const zeros = bands.flatMap((band) =>
				groups.flatMap((group) => [...emitZero(), ...emitSet(sumBase + band * 8 + group)]),
			)
			const loads = bands.flatMap((band) => [
				...(bfloat
					? [
							...emitGet(bandBase + band),
							...emitGet(col),
							...emitConstant(1),
							op.i32ShrU,
							op.i32Add,
							...emitAccess(emitSimd(simd.load64Zero), 0, 0),
							...emitSimd(simd.i32LowU),
							...emitConstant(16),
							...emitSimd(simd.i32Shl),
						]
					: [...emitAddress(bandBase + band, col), ...emitLoad()]),
				...emitSet(weightBase + band),
			])
			const mads = groups.flatMap((group) => [
				...emitAddress(groupBase + group, col),
				...emitLoad(),
				...emitSet(val),
				...bands.flatMap((band) => [
					...emitGet(weightBase + band),
					...emitGet(val),
					...emitGet(sumBase + band * 8 + group),
					...emitSimd(simd.madd),
					...emitSet(sumBase + band * 8 + group),
				]),
			])
			const stores = bands.flatMap((band) =>
				groups.flatMap((group) => [
					...emitGet(output),
					...emitOffset(token, group),
					...emitGet(stride),
					op.i32Mul,
					...emitOffset(row, band),
					op.i32Add,
					...emitConstant(2),
					op.i32Shl,
					op.i32Add,
					...emitReduce(sumBase + band * 8 + group),
					op.f32Store,
					2,
					0,
				]),
			)
			return emitLoop(
				[...emitOffset(token, width), ...emitGet(stop), op.i32GtS],
				[
					...pointers,
					...zeros,
					...emitConstant(0),
					...emitSet(col),
					...emitLoop(
						[...emitGet(col), ...emitGet(limit), op.i32GeS],
						[...loads, ...mads, ...emitIncrement(col, 16)],
					),
					...stores,
					...emitIncrement(token, width),
				],
			)
		})
		return emitLoop(
			[...emitOffset(row, height), ...emitGet(end), op.i32GtS],
			[
				...bandPointers,
				...emitGet(tile),
				...emitSet(token),
				...groupLoops,
				...emitIncrement(row, height),
			],
		)
	})
	const prologue = [
		...emitGet(columns),
		...emitConstant(bfloat ? 1 : 2),
		op.i32Shl,
		...emitSet(pitch),
		...emitGet(columns),
		...emitConstant(2),
		op.i32Shl,
		...emitSet(span),
		...emitGet(columns),
		...emitConstant(2),
		op.i32Shl,
		...emitSet(limit),
		...emitConstant(0),
		...emitSet(tile),
	]
	const tiles = emitLoop(
		[...emitGet(tile), ...emitGet(count), op.i32GeS],
		[
			...emitOffset(tile, KERNEL_TILE),
			...emitGet(count),
			...emitOffset(tile, KERNEL_TILE),
			...emitGet(count),
			op.i32LtS,
			op.select,
			...emitSet(stop),
			...emitGet(start),
			...emitSet(row),
			...bandLoops,
			...emitIncrement(tile, KERNEL_TILE),
		],
	)
	const body = [...locals, ...prologue, ...tiles, op.end]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits a 4x4 multi-row register-blocked quantized block multiply for fast mode (`strict === false`),
 * optionally using WebAssembly Relaxed SIMD `i32x4.relaxed_dot_i8x16_i7x16_add_s` for unsigned-code
 * formats (`Q5_0`, `Q4_K`, `Q6_K`).
 *
 * @param format - Quantized block weight format
 * @param relaxedDot - If `true`, emits `i32x4.relaxed_dot_i8x16_i7x16_add_s` where operands fit `[0, 127]`
 * @returns The length-prefixed WebAssembly function body
 *
 * @example
 * ```ts
 * emitFastBlockMultiply('Q4_K', true).length > 0 // true
 * ```
 */
export function emitFastBlockMultiply(
	format: 'Q8_0' | 'Q5_0' | 'Q4_K' | 'Q6_K',
	relaxedDot: boolean,
): readonly number[] {
	const op = WASM_OPCODES
	const simd = WASM_SIMD
	const geometry = GGUF_BLOCKS[format]
	const activation = computeActivationBytes(format, geometry.elements)
	const weights = 0
	const input = 1
	const output = 2
	const columns = 4
	const count = 5
	const stride = 6
	const start = 7
	const end = 8
	const blocks = 9
	const pitch = 10
	const span = 11
	const tile = 12
	const stop = 13
	const row = 14
	const token = 15
	const blk = 16
	const ptrBase = 17
	const grpBase = 21
	const quants = 25
	const scales = 26
	const sums = 27
	const scratch = 28
	const scalesLow = 29
	const scalesHigh = 30
	const minsLow = 31
	const minsHigh = 32
	const scale = 33
	const shift = 34
	const actScaleBase = 35
	const sumBase = 39
	const dotBase = 55
	const act0Base = 59
	const act1Base = 63
	const actSumBase = 67
	const wBase = 71
	const raw = 75
	const bits = 76
	const mult = 77
	const declaration = encodeVector([
		[24, WASM_TYPES.i32],
		[6, WASM_TYPES.f32],
		[39, WASM_TYPES.v128],
	])
	const q5Mask = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128]
	const q6Runs = [0, 1].flatMap((half) =>
		[0, 1, 2, 3].flatMap((part) => [0, 1].map((quarter) => [half, part, quarter] as const)),
	)
	const rowBands = [4, 1].flatMap((height) => {
		const bands = Array.from({ length: height }, (_, index) => index)
		const groupLoops = [KERNEL_GROUP, 1].flatMap((width) => {
			const groups = Array.from({ length: width }, (_, index) => index)
			const loadActScales = groups.flatMap((group) => [
				...emitAddress(grpBase + group, scales),
				...emitAccess([op.f32Load], 2, 0),
				...emitSet(actScaleBase + group),
			])
			const stepBody =
				format === 'Q8_0'
					? [
							...loadActScales,
							...groups.flatMap((group) => [
								...emitVector(emitAddress(grpBase + group, quants), 0),
								...emitSet(act0Base + group),
								...emitVector(emitAddress(grpBase + group, quants), 16),
								...emitSet(act1Base + group),
							]),
							...bands.flatMap((band) => [
								...emitHalf(ptrBase + band, 0, scratch),
								...emitSet(scale),
								...emitVector(emitGet(ptrBase + band), 2),
								...emitSet(raw),
								...emitGet(raw),
								...emitSimd(simd.i16LowS),
								...emitSet(wBase),
								...emitGet(raw),
								...emitSimd(simd.i16HighS),
								...emitSet(wBase + 1),
								...emitVector(emitGet(ptrBase + band), 18),
								...emitSet(raw),
								...emitGet(raw),
								...emitSimd(simd.i16LowS),
								...emitSet(wBase + 2),
								...emitGet(raw),
								...emitSimd(simd.i16HighS),
								...emitSet(wBase + 3),
								...groups.flatMap((group) => [
									...emitGet(wBase),
									...emitGet(act0Base + group),
									...emitSimd(simd.i16LowS),
									...emitSimd(simd.i32Dot),
									...emitGet(wBase + 1),
									...emitGet(act0Base + group),
									...emitSimd(simd.i16HighS),
									...emitSimd(simd.i32Dot),
									...emitSimd(simd.i32Add),
									...emitGet(wBase + 2),
									...emitGet(act1Base + group),
									...emitSimd(simd.i16LowS),
									...emitSimd(simd.i32Dot),
									...emitSimd(simd.i32Add),
									...emitGet(wBase + 3),
									...emitGet(act1Base + group),
									...emitSimd(simd.i16HighS),
									...emitSimd(simd.i32Dot),
									...emitSimd(simd.i32Add),
									...emitSimd(simd.convert),
									...emitGet(scale),
									...emitGet(actScaleBase + group),
									op.f32Mul,
									...emitSimd(simd.splat),
									...emitGet(sumBase + band * 4 + group),
									...emitSimd(simd.madd),
									...emitSet(sumBase + band * 4 + group),
								]),
								...emitIncrement(ptrBase + band, geometry.bytes),
							]),
						]
					: format === 'Q5_0'
						? [
								...loadActScales,
								...groups.flatMap((group) => [
									...emitVector(emitAddress(grpBase + group, quants), 0),
									...emitSet(act0Base + group),
									...emitVector(emitAddress(grpBase + group, quants), 16),
									...emitSet(act1Base + group),
									...(relaxedDot
										? [
												...emitGet(act1Base + group),
												...emitWords(0x10101010),
												...emitGet(act0Base + group),
												...emitWords(0x10101010),
												...emitZero(),
												...emitSimd(simd.i32RelaxedDotAdd),
												...emitSimd(simd.i32RelaxedDotAdd),
												...emitSet(actSumBase + group),
											]
										: []),
								]),
								...bands.flatMap((band) => [
									...emitHalf(ptrBase + band, 0, scratch),
									...emitSet(scale),
									...emitGet(ptrBase + band),
									...emitAccess([op.i32Load], 0, 2),
									...emitSimd(simd.i32Splat),
									...emitSet(bits),
									...[0, 1].flatMap((half) => [
										...emitVector(emitGet(ptrBase + band), 6),
										...(half === 0
											? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
											: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
										...emitGet(bits),
										...emitBytes(
											Array.from({ length: 16 }, (_, lane) => 2 * half + Math.floor(lane / 8)),
										),
										...emitSimd(simd.swizzle),
										...emitBytes(q5Mask),
										...emitSimd(simd.and),
										...emitBytes(q5Mask),
										...emitSimd(simd.i8Eq),
										...emitWords(0x10101010),
										...emitSimd(simd.and),
										...emitSimd(simd.or),
										...(relaxedDot
											? [...emitSet(wBase + half)]
											: [
													...emitWords(0x10101010),
													...emitSimd(simd.i8Sub),
													...emitSet(raw),
													...emitGet(raw),
													...emitSimd(simd.i16LowS),
													...emitSet(wBase + 2 * half),
													...emitGet(raw),
													...emitSimd(simd.i16HighS),
													...emitSet(wBase + 2 * half + 1),
												]),
									]),
									...groups.flatMap((group) => [
										...(relaxedDot
											? [
													...emitGet(act1Base + group),
													...emitGet(wBase + 1),
													...emitGet(act0Base + group),
													...emitGet(wBase),
													...emitZero(),
													...emitSimd(simd.i32RelaxedDotAdd),
													...emitSimd(simd.i32RelaxedDotAdd),
													...emitGet(actSumBase + group),
													...emitSimd(simd.i32Sub),
												]
											: [
													...emitGet(wBase),
													...emitGet(act0Base + group),
													...emitSimd(simd.i16LowS),
													...emitSimd(simd.i32Dot),
													...emitGet(wBase + 1),
													...emitGet(act0Base + group),
													...emitSimd(simd.i16HighS),
													...emitSimd(simd.i32Dot),
													...emitSimd(simd.i32Add),
													...emitGet(wBase + 2),
													...emitGet(act1Base + group),
													...emitSimd(simd.i16LowS),
													...emitSimd(simd.i32Dot),
													...emitSimd(simd.i32Add),
													...emitGet(wBase + 3),
													...emitGet(act1Base + group),
													...emitSimd(simd.i16HighS),
													...emitSimd(simd.i32Dot),
													...emitSimd(simd.i32Add),
												]),
										...emitSimd(simd.convert),
										...emitGet(scale),
										...emitGet(actScaleBase + group),
										op.f32Mul,
										...emitSimd(simd.splat),
										...emitGet(sumBase + band * 4 + group),
										...emitSimd(simd.madd),
										...emitSet(sumBase + band * 4 + group),
									]),
									...emitIncrement(ptrBase + band, geometry.bytes),
								]),
							]
						: format === 'Q4_K'
							? [
									...loadActScales,
									...bands.flatMap((band) => {
										const ptr = ptrBase + band
										return [
											...emitHalf(ptr, 0, scratch),
											...emitSet(scale),
											...emitHalf(ptr, 2, scratch),
											...emitSet(shift),
											...emitGet(ptr),
											...emitAccess([op.i32Load], 0, 4),
											...emitConstant(0x3f3f3f3f),
											op.i32And,
											...emitSet(scalesLow),
											...emitGet(ptr),
											...emitAccess([op.i32Load], 0, 12),
											...emitConstant(0x0f0f0f0f),
											op.i32And,
											...emitGet(ptr),
											...emitAccess([op.i32Load], 0, 4),
											...emitConstant(6),
											op.i32ShrU,
											...emitConstant(0x03030303),
											op.i32And,
											...emitConstant(4),
											op.i32Shl,
											op.i32Or,
											...emitSet(scalesHigh),
											...emitGet(ptr),
											...emitAccess([op.i32Load], 0, 8),
											...emitConstant(0x3f3f3f3f),
											op.i32And,
											...emitSet(minsLow),
											...emitGet(ptr),
											...emitAccess([op.i32Load], 0, 12),
											...emitConstant(4),
											op.i32ShrU,
											...emitConstant(0x0f0f0f0f),
											op.i32And,
											...emitGet(ptr),
											...emitAccess([op.i32Load], 0, 8),
											...emitConstant(6),
											op.i32ShrU,
											...emitConstant(0x03030303),
											op.i32And,
											...emitConstant(4),
											op.i32Shl,
											op.i32Or,
											...emitSet(minsHigh),
											...groups.flatMap((group) => [...emitZero(), ...emitSet(dotBase + group)]),
											...[0, 1, 2, 3].flatMap((chunk) =>
												[0, 1].flatMap((nibble) => {
													const index = 2 * chunk + nibble
													const qOff = 64 * chunk + 32 * nibble
													return relaxedDot
														? [
																...emitGet(index < 4 ? scalesLow : scalesHigh),
																...emitConstant(8 * (index % 4)),
																op.i32ShrU,
																...emitConstant(0xff),
																op.i32And,
																...emitSimd(simd.i32Splat),
																...emitSet(mult),
																...emitVector(emitGet(ptr), 16 + 32 * chunk),
																...(nibble === 0
																	? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
																	: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
																...emitSet(wBase),
																...emitVector(emitGet(ptr), 16 + 32 * chunk + 16),
																...(nibble === 0
																	? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
																	: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
																...emitSet(wBase + 1),
																...groups.flatMap((group) => [
																	...emitGet(dotBase + group),
																	...emitVector(emitAddress(grpBase + group, quants), qOff + 16),
																	...emitGet(wBase + 1),
																	...emitVector(emitAddress(grpBase + group, quants), qOff),
																	...emitGet(wBase),
																	...emitZero(),
																	...emitSimd(simd.i32RelaxedDotAdd),
																	...emitSimd(simd.i32RelaxedDotAdd),
																	...emitGet(mult),
																	...emitSimd(simd.i32Mul),
																	...emitSimd(simd.i32Add),
																	...emitSet(dotBase + group),
																]),
															]
														: [
																...emitGet(index < 4 ? scalesLow : scalesHigh),
																...emitConstant(8 * (index % 4)),
																op.i32ShrU,
																...emitConstant(0xff),
																op.i32And,
																...emitSimd(simd.i16Splat),
																...emitSet(mult),
																...[0, 1].flatMap((quarter) => [
																	...emitVector(emitGet(ptr), 16 + 32 * chunk + 16 * quarter),
																	...(nibble === 0
																		? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
																		: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
																	...emitSet(raw),
																	...emitGet(raw),
																	...emitSimd(simd.i16LowU),
																	...emitGet(mult),
																	...emitSimd(simd.i16Mul),
																	...emitSet(wBase),
																	...emitGet(raw),
																	...emitSimd(simd.i16HighU),
																	...emitGet(mult),
																	...emitSimd(simd.i16Mul),
																	...emitSet(wBase + 1),
																	...groups.flatMap((group) => [
																		...emitVector(
																			emitAddress(grpBase + group, quants),
																			qOff + 16 * quarter,
																		),
																		...emitSet(raw),
																		...emitGet(dotBase + group),
																		...emitGet(wBase),
																		...emitGet(raw),
																		...emitSimd(simd.i16LowS),
																		...emitSimd(simd.i32Dot),
																		...emitSimd(simd.i32Add),
																		...emitGet(wBase + 1),
																		...emitGet(raw),
																		...emitSimd(simd.i16HighS),
																		...emitSimd(simd.i32Dot),
																		...emitSimd(simd.i32Add),
																		...emitSet(dotBase + group),
																	]),
																]),
															]
												}),
											),
											...emitGet(minsLow),
											...emitSimd(simd.i32Splat),
											...emitGet(minsHigh),
											...emitSimd(simd.i32Replace),
											1,
											...emitSimd(simd.i16LowU),
											...emitSet(wBase + 2),
											...groups.flatMap((group) => [
												...emitGet(sumBase + band * 4 + group),
												...emitGet(dotBase + group),
												...emitSimd(simd.convert),
												...emitGet(scale),
												...emitGet(actScaleBase + group),
												op.f32Mul,
												...emitSimd(simd.splat),
												...emitSimd(simd.mul),
												...emitGet(wBase + 2),
												...emitVector(emitAddress(grpBase + group, sums), 0),
												...emitSimd(simd.i32Dot),
												...emitSimd(simd.convert),
												...emitGet(shift),
												...emitGet(actScaleBase + group),
												op.f32Mul,
												...emitSimd(simd.splat),
												...emitSimd(simd.mul),
												...emitSimd(simd.sub),
												...emitSimd(simd.add),
												...emitSet(sumBase + band * 4 + group),
											]),
											...emitIncrement(ptr, geometry.bytes),
										]
									}),
								]
							: [
									...loadActScales,
									...bands.flatMap((band) => {
										const ptr = ptrBase + band
										return [
											...emitHalf(ptr, 208, scratch),
											...emitSet(scale),
											...groups.flatMap((group) => [...emitZero(), ...emitSet(dotBase + group)]),
											...q6Runs.flatMap(([half, part, quarter]) => {
												const qOff = 128 * half + 32 * part + 16 * quarter
												const unpackU6 = [
													...emitVector(emitGet(ptr), 64 * half + 32 * (part % 2) + 16 * quarter),
													...(part < 2
														? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
														: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
													...emitVector(emitGet(ptr), 128 + 32 * half + 16 * quarter),
													...(part === 0
														? []
														: [...emitConstant(2 * part), ...emitSimd(simd.i8ShrU)]),
													...emitWords(0x03030303),
													...emitSimd(simd.and),
													...emitConstant(4),
													...emitSimd(simd.i8Shl),
													...emitSimd(simd.or),
												]
												return relaxedDot
													? [
															...emitGet(ptr),
															...emitAccess([op.i32Load8S], 0, 192 + 8 * half + 2 * part + quarter),
															...emitSimd(simd.i32Splat),
															...emitSet(mult),
															...unpackU6,
															...emitSet(wBase),
															...groups.flatMap((group) => [
																...emitVector(emitAddress(grpBase + group, quants), qOff),
																...emitSet(raw),
																...emitGet(dotBase + group),
																...emitGet(raw),
																...emitGet(wBase),
																...emitZero(),
																...emitSimd(simd.i32RelaxedDotAdd),
																...emitGet(raw),
																...emitWords(0x20202020),
																...emitZero(),
																...emitSimd(simd.i32RelaxedDotAdd),
																...emitSimd(simd.i32Sub),
																...emitGet(mult),
																...emitSimd(simd.i32Mul),
																...emitSimd(simd.i32Add),
																...emitSet(dotBase + group),
															]),
														]
													: [
															...emitGet(ptr),
															...emitAccess([op.i32Load8S], 0, 192 + 8 * half + 2 * part + quarter),
															...emitSimd(simd.i16Splat),
															...emitSet(mult),
															...unpackU6,
															...emitWords(0x20202020),
															...emitSimd(simd.i8Sub),
															...emitSet(raw),
															...emitGet(raw),
															...emitSimd(simd.i16LowS),
															...emitGet(mult),
															...emitSimd(simd.i16Mul),
															...emitSet(wBase),
															...emitGet(raw),
															...emitSimd(simd.i16HighS),
															...emitGet(mult),
															...emitSimd(simd.i16Mul),
															...emitSet(wBase + 1),
															...groups.flatMap((group) => [
																...emitVector(emitAddress(grpBase + group, quants), qOff),
																...emitSet(raw),
																...emitGet(dotBase + group),
																...emitGet(wBase),
																...emitGet(raw),
																...emitSimd(simd.i16LowS),
																...emitSimd(simd.i32Dot),
																...emitSimd(simd.i32Add),
																...emitGet(wBase + 1),
																...emitGet(raw),
																...emitSimd(simd.i16HighS),
																...emitSimd(simd.i32Dot),
																...emitSimd(simd.i32Add),
																...emitSet(dotBase + group),
															]),
														]
											}),
											...groups.flatMap((group) => [
												...emitGet(dotBase + group),
												...emitSimd(simd.convert),
												...emitGet(scale),
												...emitGet(actScaleBase + group),
												op.f32Mul,
												...emitSimd(simd.splat),
												...emitGet(sumBase + band * 4 + group),
												...emitSimd(simd.madd),
												...emitSet(sumBase + band * 4 + group),
											]),
											...emitIncrement(ptr, geometry.bytes),
										]
									}),
								]
			return emitLoop(
				[...emitOffset(token, width), ...emitGet(stop), op.i32GtS],
				[
					...groups.flatMap((group) => [
						...emitGet(input),
						...emitOffset(token, group),
						...emitGet(span),
						op.i32Mul,
						op.i32Add,
						...emitSet(grpBase + group),
					]),
					...bands.flatMap((band) => [
						...emitGet(weights),
						...emitOffset(row, band),
						...emitGet(pitch),
						op.i32Mul,
						op.i32Add,
						...emitSet(ptrBase + band),
						...groups.flatMap((group) => [...emitZero(), ...emitSet(sumBase + band * 4 + group)]),
					]),
					...emitConstant(0),
					...emitSet(quants),
					...emitGet(columns),
					...emitSet(scales),
					...emitGet(columns),
					...emitGet(blocks),
					...emitConstant(2),
					op.i32Shl,
					op.i32Add,
					...emitSet(sums),
					...emitConstant(0),
					...emitSet(blk),
					...emitLoop(
						[...emitGet(blk), ...emitGet(blocks), op.i32GeS],
						[
							...stepBody,
							...emitIncrement(quants, geometry.elements),
							...emitIncrement(scales, 4),
							...emitIncrement(sums, 16),
							...emitIncrement(blk, 1),
						],
					),
					...bands.flatMap((band) =>
						groups.flatMap((group) => [
							...emitGet(output),
							...emitOffset(token, group),
							...emitGet(stride),
							op.i32Mul,
							...emitOffset(row, band),
							op.i32Add,
							...emitConstant(2),
							op.i32Shl,
							op.i32Add,
							...emitReduce(sumBase + band * 4 + group),
							op.f32Store,
							2,
							0,
						]),
					),
					...emitIncrement(token, width),
				],
			)
		})
		return emitLoop(
			[...emitOffset(row, height), ...emitGet(end), op.i32GtS],
			[...emitGet(tile), ...emitSet(token), ...groupLoops, ...emitIncrement(row, height)],
		)
	})
	const prologue = [
		...emitGet(columns),
		...emitConstant(Math.log2(geometry.elements)),
		op.i32ShrU,
		...emitSet(blocks),
		...emitGet(blocks),
		...emitConstant(geometry.bytes),
		op.i32Mul,
		...emitSet(pitch),
		...emitGet(blocks),
		...emitConstant(activation),
		op.i32Mul,
		...emitSet(span),
		...emitConstant(0),
		...emitSet(tile),
	]
	const tiles = emitLoop(
		[...emitGet(tile), ...emitGet(count), op.i32GeS],
		[
			...emitOffset(tile, KERNEL_TILE),
			...emitGet(count),
			...emitOffset(tile, KERNEL_TILE),
			...emitGet(count),
			op.i32LtS,
			op.select,
			...emitSet(stop),
			...emitGet(start),
			...emitSet(row),
			...rowBands,
			...emitIncrement(tile, KERNEL_TILE),
		],
	)
	const body = [...declaration, ...prologue, ...tiles, op.end]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits a share wrapper around an activation quantizer: `quantizeShare(input, output, columns,
 * start, end)` quantizes rows `[start, end)` by forwarding offset pointers into the base quantizer.
 *
 * @param elements - Values per quantized block (`32` for `Q8_0`, `256` for `Q8_K`)
 * @param activation - Bytes per quantized block
 * @param targetIndex - Function index of the underlying `quantizeQ8_0` or `quantizeQ8_K` export
 * @returns The length-prefixed WebAssembly function body
 *
 * @example
 * ```ts
 * emitQuantizeShare(32, 36, 9).length > 0 // true
 * ```
 */
export function emitQuantizeShare(
	elements: number,
	activation: number,
	targetIndex: number,
): readonly number[] {
	const op = WASM_OPCODES
	const body = [
		0,
		...emitGet(0),
		...emitGet(3),
		...emitGet(2),
		op.i32Mul,
		...emitConstant(2),
		op.i32Shl,
		op.i32Add,
		...emitGet(1),
		...emitGet(3),
		...emitGet(2),
		...emitConstant(Math.log2(elements)),
		op.i32ShrU,
		op.i32Mul,
		...emitConstant(activation),
		op.i32Mul,
		op.i32Add,
		...emitGet(2),
		...emitGet(4),
		...emitGet(3),
		op.i32Sub,
		op.call,
		...encodeUnsigned(targetIndex),
		op.end,
	]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits the token scatter-add loop for `emitMultiplyTranspose`, accumulating `dy * w[0..vecCount-1]`
 * into `output[tok * columns + col + colOffset]`.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses `f32x4.relaxed_madd`
 * @param vecCount - Number of decoded `f32x4` weight vectors held in locals `22 .. 22 + vecCount - 1`
 * @param colOffset - Element offset within the current weight block
 * @returns WebAssembly instructions for the token scatter loop
 *
 * @example
 * ```ts
 * emitTransposeScatter(true, 1, 0).length > 0 // true
 * ```
 */
export function emitTransposeScatter(
	strict: boolean,
	vecCount: number,
	colOffset: number,
): readonly number[] {
	const op = WASM_OPCODES
	const simd = WASM_SIMD
	const input = 1
	const output = 2
	const columns = 4
	const count = 5
	const stride = 6
	const col = 9
	const row = 10
	const tok = 11
	const dst = 14
	const wBase = 22
	const dy = 34
	return [
		...emitConstant(0),
		...emitSet(tok),
		...emitLoop(
			[...emitGet(tok), ...emitGet(count), op.i32GeS],
			[
				...emitGet(input),
				...emitGet(tok),
				...emitGet(stride),
				op.i32Mul,
				...emitGet(row),
				op.i32Add,
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				...emitSimd(simd.splat),
				...emitSet(dy),
				...emitGet(output),
				...emitGet(tok),
				...emitGet(columns),
				op.i32Mul,
				...emitOffset(col, colOffset),
				op.i32Add,
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitSet(dst),
				...Array.from({ length: vecCount }, (_, index) => [
					...emitGet(dst),
					...emitMultiplyAdd(
						strict,
						emitGet(dy),
						emitGet(wBase + index),
						emitVector(emitGet(dst), 16 * index),
					),
					...emitAccess(emitSimd(simd.store), 2, 16 * index),
				]).flat(),
				...emitIncrement(tok, 1),
			],
		),
	]
}

/**
 * Emits widening of 16 bytes in local `30` (`raw`) into four scaled `f32x4` vectors in locals
 * `22 + destBase .. 22 + destBase + 3` for `emitMultiplyTranspose`.
 *
 * @param destBase - Destination offset among locals `w[0..7]`
 * @param unsigned - If `true`, widens unsigned nibbles and subtracts `minVec` (`local 33`); if `false`, widens signed bytes
 * @returns WebAssembly instructions for the widening sequence
 *
 * @example
 * ```ts
 * emitTransposeWiden16(0, false).length > 0 // true
 * ```
 */
export function emitTransposeWiden16(destBase: number, unsigned: boolean): readonly number[] {
	const simd = WASM_SIMD
	const wBase = 22
	const raw = 30
	const scVec = 32
	const minVec = 33
	const tmp16 = 35
	const lowOp = unsigned ? simd.i16LowU : simd.i16LowS
	const highOp = unsigned ? simd.i16HighU : simd.i16HighS
	const tail = unsigned ? [...emitGet(minVec), ...emitSimd(simd.sub)] : []
	return [
		...emitGet(raw),
		...emitSimd(lowOp),
		...emitSet(tmp16),
		...emitGet(tmp16),
		...emitSimd(simd.i32LowS),
		...emitSimd(simd.convert),
		...emitGet(scVec),
		...emitSimd(simd.mul),
		...tail,
		...emitSet(wBase + destBase),
		...emitGet(tmp16),
		...emitSimd(simd.i32HighS),
		...emitSimd(simd.convert),
		...emitGet(scVec),
		...emitSimd(simd.mul),
		...tail,
		...emitSet(wBase + destBase + 1),
		...emitGet(raw),
		...emitSimd(highOp),
		...emitSet(tmp16),
		...emitGet(tmp16),
		...emitSimd(simd.i32LowS),
		...emitSimd(simd.convert),
		...emitGet(scVec),
		...emitSimd(simd.mul),
		...tail,
		...emitSet(wBase + destBase + 2),
		...emitGet(tmp16),
		...emitSimd(simd.i32HighS),
		...emitSimd(simd.convert),
		...emitGet(scVec),
		...emitSimd(simd.mul),
		...tail,
		...emitSet(wBase + destBase + 3),
	]
}

/**
 * Emits a transposed matrix multiply `dX[t, c] += sum_r dY[t, r] * W[r, c]` over column share
 * `[start, end)` for any declared `WeightFormat`, without widening frozen quantized matrices to
 * memory.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses `f32x4.relaxed_madd`
 * @param format - Storage format of weight matrix `W` (`[rows, columns]`)
 * @returns The length-prefixed WebAssembly function body
 *
 * @example
 * ```ts
 * emitMultiplyTranspose(true, 'Q8_0').length > 0 // true
 * ```
 */
export function emitMultiplyTranspose(strict: boolean, format: WeightFormat): readonly number[] {
	const op = WASM_OPCODES
	const simd = WASM_SIMD
	const geometry = GGUF_BLOCKS[format]
	const step = format === 'F32' || format === 'BF16' ? 4 : geometry.elements
	const weights = 0
	const rows = 3
	const columns = 4
	const start = 7
	const end = 8
	const col = 9
	const row = 10
	const rowBytes = 12
	const blkPtr = 13
	const scratch = 15
	const scalesLow = 16
	const scalesHigh = 17
	const minsLow = 18
	const minsHigh = 19
	const scale = 20
	const shift = 21
	const wBase = 22
	const raw = 30
	const bits = 31
	const scVec = 32
	const minVec = 33
	const declaration = encodeVector([
		[11, WASM_TYPES.i32],
		[2, WASM_TYPES.f32],
		[14, WASM_TYPES.v128],
	])
	const q5Mask = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128]
	const q6Runs = [0, 1].flatMap((half) =>
		[0, 1, 2, 3].flatMap((part) => [0, 1].map((quarter) => [half, part, quarter] as const)),
	)
	const computeRowBytes =
		format === 'F32'
			? [...emitGet(columns), ...emitConstant(2), op.i32Shl, ...emitSet(rowBytes)]
			: format === 'BF16'
				? [...emitGet(columns), ...emitConstant(1), op.i32Shl, ...emitSet(rowBytes)]
				: [
						...emitGet(columns),
						...emitConstant(Math.log2(geometry.elements)),
						op.i32ShrU,
						...emitConstant(geometry.bytes),
						op.i32Mul,
						...emitSet(rowBytes),
					]
	const computeBlkPtr =
		format === 'F32'
			? [
					...emitGet(weights),
					...emitGet(row),
					...emitGet(rowBytes),
					op.i32Mul,
					op.i32Add,
					...emitGet(col),
					...emitConstant(2),
					op.i32Shl,
					op.i32Add,
					...emitSet(blkPtr),
				]
			: format === 'BF16'
				? [
						...emitGet(weights),
						...emitGet(row),
						...emitGet(rowBytes),
						op.i32Mul,
						op.i32Add,
						...emitGet(col),
						...emitConstant(1),
						op.i32Shl,
						op.i32Add,
						...emitSet(blkPtr),
					]
				: [
						...emitGet(weights),
						...emitGet(row),
						...emitGet(rowBytes),
						op.i32Mul,
						op.i32Add,
						...emitGet(col),
						...emitConstant(Math.log2(geometry.elements)),
						op.i32ShrU,
						...emitConstant(geometry.bytes),
						op.i32Mul,
						op.i32Add,
						...emitSet(blkPtr),
					]
	const rowBody =
		format === 'F32'
			? [
					...emitGet(blkPtr),
					...emitLoad(),
					...emitSet(wBase),
					...emitTransposeScatter(strict, 1, 0),
				]
			: format === 'BF16'
				? [
						...emitGet(blkPtr),
						...emitAccess(emitSimd(simd.load64Zero), 0, 0),
						...emitSimd(simd.i32LowU),
						...emitConstant(16),
						...emitSimd(simd.i32Shl),
						...emitSet(wBase),
						...emitTransposeScatter(strict, 1, 0),
					]
				: format === 'Q8_0'
					? [
							...emitHalf(blkPtr, 0, scratch),
							...emitSimd(simd.splat),
							...emitSet(scVec),
							...emitVector(emitGet(blkPtr), 2),
							...emitSet(raw),
							...emitTransposeWiden16(0, false),
							...emitVector(emitGet(blkPtr), 18),
							...emitSet(raw),
							...emitTransposeWiden16(4, false),
							...emitTransposeScatter(strict, 8, 0),
						]
					: format === 'Q5_0'
						? [
								...emitHalf(blkPtr, 0, scratch),
								...emitSimd(simd.splat),
								...emitSet(scVec),
								...emitGet(blkPtr),
								...emitAccess([op.i32Load], 0, 2),
								...emitSimd(simd.i32Splat),
								...emitSet(bits),
								...[0, 1].flatMap((half) => [
									...emitVector(emitGet(blkPtr), 6),
									...(half === 0
										? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
										: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
									...emitGet(bits),
									...emitBytes(
										Array.from({ length: 16 }, (_, lane) => 2 * half + Math.floor(lane / 8)),
									),
									...emitSimd(simd.swizzle),
									...emitBytes(q5Mask),
									...emitSimd(simd.and),
									...emitBytes(q5Mask),
									...emitSimd(simd.i8Eq),
									...emitWords(0x10101010),
									...emitSimd(simd.and),
									...emitSimd(simd.or),
									...emitWords(0x10101010),
									...emitSimd(simd.i8Sub),
									...emitSet(raw),
									...emitTransposeWiden16(4 * half, false),
								]),
								...emitTransposeScatter(strict, 8, 0),
							]
						: format === 'Q4_K'
							? [
									...emitHalf(blkPtr, 0, scratch),
									...emitSet(scale),
									...emitHalf(blkPtr, 2, scratch),
									...emitSet(shift),
									...emitGet(blkPtr),
									...emitAccess([op.i32Load], 0, 4),
									...emitConstant(0x3f3f3f3f),
									op.i32And,
									...emitSet(scalesLow),
									...emitGet(blkPtr),
									...emitAccess([op.i32Load], 0, 12),
									...emitConstant(0x0f0f0f0f),
									op.i32And,
									...emitGet(blkPtr),
									...emitAccess([op.i32Load], 0, 4),
									...emitConstant(6),
									op.i32ShrU,
									...emitConstant(0x03030303),
									op.i32And,
									...emitConstant(4),
									op.i32Shl,
									op.i32Or,
									...emitSet(scalesHigh),
									...emitGet(blkPtr),
									...emitAccess([op.i32Load], 0, 8),
									...emitConstant(0x3f3f3f3f),
									op.i32And,
									...emitSet(minsLow),
									...emitGet(blkPtr),
									...emitAccess([op.i32Load], 0, 12),
									...emitConstant(4),
									op.i32ShrU,
									...emitConstant(0x0f0f0f0f),
									op.i32And,
									...emitGet(blkPtr),
									...emitAccess([op.i32Load], 0, 8),
									...emitConstant(6),
									op.i32ShrU,
									...emitConstant(0x03030303),
									op.i32And,
									...emitConstant(4),
									op.i32Shl,
									op.i32Or,
									...emitSet(minsHigh),
									...[0, 1, 2, 3].flatMap((chunk) =>
										[0, 1].flatMap((nibble) => {
											const index = 2 * chunk + nibble
											return [
												...emitGet(scale),
												...emitGet(index < 4 ? scalesLow : scalesHigh),
												...emitConstant(8 * (index % 4)),
												op.i32ShrU,
												...emitConstant(0xff),
												op.i32And,
												op.f32ConvertI32S,
												op.f32Mul,
												...emitSimd(simd.splat),
												...emitSet(scVec),
												...emitGet(shift),
												...emitGet(index < 4 ? minsLow : minsHigh),
												...emitConstant(8 * (index % 4)),
												op.i32ShrU,
												...emitConstant(0xff),
												op.i32And,
												op.f32ConvertI32S,
												op.f32Mul,
												...emitSimd(simd.splat),
												...emitSet(minVec),
												...emitVector(emitGet(blkPtr), 16 + 32 * chunk),
												...(nibble === 0
													? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
													: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
												...emitSet(raw),
												...emitTransposeWiden16(0, true),
												...emitVector(emitGet(blkPtr), 16 + 32 * chunk + 16),
												...(nibble === 0
													? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
													: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
												...emitSet(raw),
												...emitTransposeWiden16(4, true),
												...emitTransposeScatter(strict, 8, 32 * index),
											]
										}),
									),
								]
							: [
									...emitHalf(blkPtr, 208, scratch),
									...emitSet(scale),
									...q6Runs.flatMap(([half, part, quarter]) => [
										...emitGet(scale),
										...emitGet(blkPtr),
										...emitAccess([op.i32Load8S], 0, 192 + 8 * half + 2 * part + quarter),
										op.f32ConvertI32S,
										op.f32Mul,
										...emitSimd(simd.splat),
										...emitSet(scVec),
										...emitVector(emitGet(blkPtr), 64 * half + 32 * (part % 2) + 16 * quarter),
										...(part < 2
											? [...emitWords(0x0f0f0f0f), ...emitSimd(simd.and)]
											: [...emitConstant(4), ...emitSimd(simd.i8ShrU)]),
										...emitVector(emitGet(blkPtr), 128 + 32 * half + 16 * quarter),
										...(part === 0 ? [] : [...emitConstant(2 * part), ...emitSimd(simd.i8ShrU)]),
										...emitWords(0x03030303),
										...emitSimd(simd.and),
										...emitConstant(4),
										...emitSimd(simd.i8Shl),
										...emitSimd(simd.or),
										...emitWords(0x20202020),
										...emitSimd(simd.i8Sub),
										...emitSet(raw),
										...emitTransposeWiden16(0, false),
										...emitTransposeScatter(strict, 4, 128 * half + 32 * part + 16 * quarter),
									]),
								]
	const body = [
		...declaration,
		...computeRowBytes,
		...emitGet(start),
		...emitSet(col),
		...emitLoop(
			[...emitGet(col), ...emitGet(end), op.i32GeS],
			[
				...emitConstant(0),
				...emitSet(row),
				...emitLoop(
					[...emitGet(row), ...emitGet(rows), op.i32GeS],
					[...computeBlkPtr, ...rowBody, ...emitIncrement(row, 1)],
				),
				...emitIncrement(col, step),
			],
		),
		op.end,
	]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits the WASM `normalize(gain, source, target, width, stride, spacing, epsLo, epsHi, start,
 * end)` export. Under `strict === true`, squares sum sequentially in `f64` and elements store as
 * `f32.demote_f64((gain * value) * scale)` to match `writeNormedRows` bit for bit.
 *
 * @param strict - If `true`, uses sequential `f64` reduction; if `false`, uses SIMD `f32x4`
 * @returns The length-prefixed WebAssembly function body
 *
 * @example
 * ```ts
 * emitNormalize(true).length > 0 // true
 * ```
 */
export function emitNormalize(strict: boolean): readonly number[] {
	const op = WASM_OPCODES
	const simd = WASM_SIMD
	const gain = 0
	const source = 1
	const target = 2
	const width = 3
	const stride = 4
	const spacing = 5
	const epsLo = 6
	const epsHi = 7
	const start = 8
	const end = 9
	const row = 10
	const col = 11
	const src = 12
	const dst = 13
	const eps = 14
	const acc = 15
	const vsum = 16
	const vscale = 17
	const declaration = encodeVector([
		[4, WASM_TYPES.i32],
		[2, WASM_TYPES.f64],
		[2, WASM_TYPES.v128],
	])
	const loadEps = [
		...emitGet(epsHi),
		op.i64ExtendI32U,
		op.i64Const,
		...encodeUnsigned(32),
		op.i64Shl,
		...emitGet(epsLo),
		op.i64ExtendI32U,
		op.i64Or,
		op.f64ReinterpretI64,
		...emitSet(eps),
	]
	const strictRow = [
		...emitFloat64(0),
		...emitSet(acc),
		...emitConstant(0),
		...emitSet(col),
		...emitLoop(
			[...emitGet(col), ...emitGet(width), op.i32GeS],
			[
				...emitGet(acc),
				...emitGet(src),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				...emitGet(src),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				op.f64Mul,
				op.f64Add,
				...emitSet(acc),
				...emitIncrement(col, 1),
			],
		),
		...emitFloat64(1),
		...emitGet(acc),
		...emitGet(width),
		op.f64ConvertI32S,
		op.f64Div,
		...emitGet(eps),
		op.f64Add,
		op.f64Sqrt,
		op.f64Div,
		...emitSet(acc),
		...emitConstant(0),
		...emitSet(col),
		...emitLoop(
			[...emitGet(col), ...emitGet(width), op.i32GeS],
			[
				...emitGet(dst),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitGet(gain),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				...emitGet(src),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				op.f64Mul,
				...emitGet(acc),
				op.f64Mul,
				op.f32DemoteF64,
				op.f32Store,
				2,
				0,
				...emitIncrement(col, 1),
			],
		),
	]
	const fastRow = [
		...emitZero(),
		...emitSet(vsum),
		...emitConstant(0),
		...emitSet(col),
		...emitLoop(
			[...emitOffset(col, 4), ...emitGet(width), op.i32GtS],
			[
				...emitGet(src),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitLoad(),
				...emitSet(vscale),
				...emitGet(vscale),
				...emitGet(vscale),
				...emitGet(vsum),
				...emitSimd(simd.madd),
				...emitSet(vsum),
				...emitIncrement(col, 4),
			],
		),
		...emitLane(vsum, 0),
		op.f64PromoteF32,
		...emitLane(vsum, 1),
		op.f64PromoteF32,
		op.f64Add,
		...emitLane(vsum, 2),
		op.f64PromoteF32,
		...emitLane(vsum, 3),
		op.f64PromoteF32,
		op.f64Add,
		op.f64Add,
		...emitSet(acc),
		...emitLoop(
			[...emitGet(col), ...emitGet(width), op.i32GeS],
			[
				...emitGet(acc),
				...emitGet(src),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				...emitGet(src),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				op.f64Mul,
				op.f64Add,
				...emitSet(acc),
				...emitIncrement(col, 1),
			],
		),
		...emitFloat64(1),
		...emitGet(acc),
		...emitGet(width),
		op.f64ConvertI32S,
		op.f64Div,
		...emitGet(eps),
		op.f64Add,
		op.f64Sqrt,
		op.f64Div,
		...emitSet(acc),
		...emitGet(acc),
		op.f32DemoteF64,
		...emitSimd(simd.splat),
		...emitSet(vscale),
		...emitConstant(0),
		...emitSet(col),
		...emitLoop(
			[...emitOffset(col, 4), ...emitGet(width), op.i32GtS],
			[
				...emitGet(dst),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitGet(gain),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitLoad(),
				...emitGet(src),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitLoad(),
				...emitSimd(simd.mul),
				...emitGet(vscale),
				...emitSimd(simd.mul),
				...emitStore(),
				...emitIncrement(col, 4),
			],
		),
		...emitLoop(
			[...emitGet(col), ...emitGet(width), op.i32GeS],
			[
				...emitGet(dst),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitGet(gain),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				...emitGet(src),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				op.f64Mul,
				...emitGet(acc),
				op.f64Mul,
				op.f32DemoteF64,
				op.f32Store,
				2,
				0,
				...emitIncrement(col, 1),
			],
		),
	]
	const body = [
		...declaration,
		...loadEps,
		...emitGet(start),
		...emitSet(row),
		...emitLoop(
			[...emitGet(row), ...emitGet(end), op.i32GeS],
			[
				...emitGet(source),
				...emitGet(row),
				...emitGet(stride),
				op.i32Mul,
				op.i32Add,
				...emitSet(src),
				...emitGet(target),
				...emitGet(row),
				...emitGet(spacing),
				op.i32Mul,
				op.i32Add,
				...emitSet(dst),
				...(strict ? strictRow : fastRow),
				...emitIncrement(row, 1),
			],
		),
		op.end,
	]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits the WASM `rotate(base, stride, heads, head, pairs, interleaved, table, start, end)` export,
 * matching `turnRotary` bit for bit in `f64` with `f32.demote_f64` stores.
 *
 * @returns The length-prefixed WebAssembly function body
 *
 * @example
 * ```ts
 * emitRotate().length > 0 // true
 * ```
 */
export function emitRotate(): readonly number[] {
	const op = WASM_OPCODES
	const base = 0
	const stride = 1
	const heads = 2
	const head = 3
	const pairs = 4
	const interleaved = 5
	const table = 6
	const start = 7
	const end = 8
	const item = 9
	const rowBase = 10
	const tabBase = 11
	const pair = 12
	const offA = 13
	const offB = 14
	const cos = 15
	const sin = 16
	const a = 17
	const b = 18
	const declaration = encodeVector([
		[6, WASM_TYPES.i32],
		[4, WASM_TYPES.f64],
	])
	const body = [
		...declaration,
		...emitGet(start),
		...emitSet(item),
		...emitLoop(
			[...emitGet(item), ...emitGet(end), op.i32GeS],
			[
				...emitGet(base),
				...emitGet(item),
				...emitGet(heads),
				op.i32DivU,
				...emitGet(stride),
				op.i32Mul,
				op.i32Add,
				...emitGet(item),
				...emitGet(heads),
				op.i32RemU,
				...emitGet(head),
				op.i32Mul,
				op.i32Add,
				...emitSet(rowBase),
				...emitGet(table),
				...emitGet(item),
				...emitGet(heads),
				op.i32DivU,
				...emitGet(pairs),
				op.i32Mul,
				...emitConstant(4),
				op.i32Shl,
				op.i32Add,
				...emitSet(tabBase),
				...emitConstant(0),
				...emitSet(pair),
				...emitLoop(
					[...emitGet(pair), ...emitGet(pairs), op.i32GeS],
					[
						...emitGet(tabBase),
						...emitGet(pair),
						...emitConstant(4),
						op.i32Shl,
						op.i32Add,
						...emitAccess([op.f64Load], 3, 0),
						...emitSet(cos),
						...emitGet(tabBase),
						...emitGet(pair),
						...emitConstant(4),
						op.i32Shl,
						op.i32Add,
						...emitAccess([op.f64Load], 3, 8),
						...emitSet(sin),
						...emitGet(interleaved),
						op.if,
						WASM_TYPES.empty,
						...emitGet(rowBase),
						...emitGet(pair),
						...emitConstant(3),
						op.i32Shl,
						op.i32Add,
						...emitSet(offA),
						...emitGet(offA),
						...emitConstant(4),
						op.i32Add,
						...emitSet(offB),
						op.else,
						...emitGet(rowBase),
						...emitGet(pair),
						...emitConstant(2),
						op.i32Shl,
						op.i32Add,
						...emitSet(offA),
						...emitGet(offA),
						...emitGet(pairs),
						...emitConstant(2),
						op.i32Shl,
						op.i32Add,
						...emitSet(offB),
						op.end,
						...emitGet(offA),
						...emitAccess([op.f32Load], 2, 0),
						op.f64PromoteF32,
						...emitSet(a),
						...emitGet(offB),
						...emitAccess([op.f32Load], 2, 0),
						op.f64PromoteF32,
						...emitSet(b),
						...emitGet(offA),
						...emitGet(a),
						...emitGet(cos),
						op.f64Mul,
						...emitGet(b),
						...emitGet(sin),
						op.f64Mul,
						op.f64Sub,
						op.f32DemoteF64,
						op.f32Store,
						2,
						0,
						...emitGet(offB),
						...emitGet(a),
						...emitGet(sin),
						op.f64Mul,
						...emitGet(b),
						...emitGet(cos),
						op.f64Mul,
						op.f64Add,
						op.f32DemoteF64,
						op.f32Store,
						2,
						0,
						...emitIncrement(pair, 1),
					],
				),
				...emitIncrement(item, 1),
			],
		),
		op.end,
	]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits the WASM `unit(base, stride, rows, width, epsLo, epsHi, start, end)` export, scaling
 * contiguous heads to unit L2 norm in place. Under `strict === true`, squares sum sequentially in
 * `f64` to match `writeUnitRows` bit for bit.
 *
 * @param strict - If `true`, uses sequential `f64` reduction; if `false`, uses SIMD `f32x4`
 * @returns The length-prefixed WebAssembly function body
 *
 * @example
 * ```ts
 * emitUnit(true).length > 0 // true
 * ```
 */
export function emitUnit(strict: boolean): readonly number[] {
	const op = WASM_OPCODES
	const simd = WASM_SIMD
	const base = 0
	const stride = 1
	const rows = 2
	const width = 3
	const epsLo = 4
	const epsHi = 5
	const start = 6
	const end = 7
	const item = 8
	const col = 9
	const ptr = 10
	const rowBytes = 11
	const eps = 12
	const acc = 13
	const vsum = 14
	const vscale = 15
	const declaration = encodeVector([
		[4, WASM_TYPES.i32],
		[2, WASM_TYPES.f64],
		[2, WASM_TYPES.v128],
	])
	const strictHead = [
		...emitFloat64(0),
		...emitSet(acc),
		...emitConstant(0),
		...emitSet(col),
		...emitLoop(
			[...emitGet(col), ...emitGet(width), op.i32GeS],
			[
				...emitGet(acc),
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				op.f64Mul,
				op.f64Add,
				...emitSet(acc),
				...emitIncrement(col, 1),
			],
		),
		...emitFloat64(1),
		...emitGet(acc),
		...emitGet(eps),
		op.f64Add,
		op.f64Sqrt,
		op.f64Div,
		...emitSet(acc),
		...emitConstant(0),
		...emitSet(col),
		...emitLoop(
			[...emitGet(col), ...emitGet(width), op.i32GeS],
			[
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				...emitGet(acc),
				op.f64Mul,
				op.f32DemoteF64,
				op.f32Store,
				2,
				0,
				...emitIncrement(col, 1),
			],
		),
	]
	const fastHead = [
		...emitZero(),
		...emitSet(vsum),
		...emitConstant(0),
		...emitSet(col),
		...emitLoop(
			[...emitOffset(col, 4), ...emitGet(width), op.i32GtS],
			[
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitLoad(),
				...emitSet(vscale),
				...emitGet(vscale),
				...emitGet(vscale),
				...emitGet(vsum),
				...emitSimd(simd.madd),
				...emitSet(vsum),
				...emitIncrement(col, 4),
			],
		),
		...emitLane(vsum, 0),
		op.f64PromoteF32,
		...emitLane(vsum, 1),
		op.f64PromoteF32,
		op.f64Add,
		...emitLane(vsum, 2),
		op.f64PromoteF32,
		...emitLane(vsum, 3),
		op.f64PromoteF32,
		op.f64Add,
		op.f64Add,
		...emitSet(acc),
		...emitLoop(
			[...emitGet(col), ...emitGet(width), op.i32GeS],
			[
				...emitGet(acc),
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				op.f64Mul,
				op.f64Add,
				...emitSet(acc),
				...emitIncrement(col, 1),
			],
		),
		...emitFloat64(1),
		...emitGet(acc),
		...emitGet(eps),
		op.f64Add,
		op.f64Sqrt,
		op.f64Div,
		...emitSet(acc),
		...emitGet(acc),
		op.f32DemoteF64,
		...emitSimd(simd.splat),
		...emitSet(vscale),
		...emitConstant(0),
		...emitSet(col),
		...emitLoop(
			[...emitOffset(col, 4), ...emitGet(width), op.i32GtS],
			[
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitLoad(),
				...emitGet(vscale),
				...emitSimd(simd.mul),
				...emitStore(),
				...emitIncrement(col, 4),
			],
		),
		...emitLoop(
			[...emitGet(col), ...emitGet(width), op.i32GeS],
			[
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitGet(ptr),
				...emitGet(col),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				...emitGet(acc),
				op.f64Mul,
				op.f32DemoteF64,
				op.f32Store,
				2,
				0,
				...emitIncrement(col, 1),
			],
		),
	]
	const body = [
		...declaration,
		...emitGet(epsHi),
		op.i64ExtendI32U,
		op.i64Const,
		...encodeUnsigned(32),
		op.i64Shl,
		...emitGet(epsLo),
		op.i64ExtendI32U,
		op.i64Or,
		op.f64ReinterpretI64,
		...emitSet(eps),
		...emitGet(width),
		...emitConstant(2),
		op.i32Shl,
		...emitSet(rowBytes),
		...emitGet(start),
		...emitSet(item),
		...emitLoop(
			[...emitGet(item), ...emitGet(end), op.i32GeS],
			[
				...emitGet(base),
				...emitGet(item),
				...emitGet(rows),
				op.i32DivU,
				...emitGet(stride),
				op.i32Mul,
				op.i32Add,
				...emitGet(item),
				...emitGet(rows),
				op.i32RemU,
				...emitGet(rowBytes),
				op.i32Mul,
				op.i32Add,
				...emitSet(ptr),
				...(strict ? strictHead : fastHead),
				...emitIncrement(item, 1),
			],
		),
		op.end,
	]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits the WASM `decay(base, stride, bias, factor, values, start, end)` export, applying sigmoid
 * to delta-block betas and softplus-scaled exponential decay to alphas in place using pure-WASM
 * `f64` `log1p` without extra host imports.
 *
 * @param strict - If `true`, calls internal `exponentiate` (index 2); if `false`, calls `env.exp` (index 0)
 * @returns The length-prefixed WebAssembly function body
 *
 * @example
 * ```ts
 * emitDecay(true).length > 0 // true
 * ```
 */
export function emitDecay(strict: boolean): readonly number[] {
	const op = WASM_OPCODES
	const expFn = strict ? 2 : 0
	const base = 0
	const stride = 1
	const bias = 2
	const factor = 3
	const values = 4
	const start = 5
	const end = 6
	const item = 7
	const head = 8
	const atBeta = 9
	const atAlpha = 10
	const k = 11
	const bits = 12
	const raised = 13
	const u = 14
	const y = 15
	const c = 16
	const s = 17
	const z = 18
	const softplus = 19
	const declaration = encodeVector([
		[5, WASM_TYPES.i32],
		[1, WASM_TYPES.i64],
		[7, WASM_TYPES.f64],
	])
	const coeffs = [1 / 19, 1 / 17, 1 / 15, 1 / 13, 1 / 11, 1 / 9, 1 / 7, 1 / 5, 1 / 3]
	const horner = coeffs.flatMap((coeff, index) =>
		index === 0
			? [...emitFloat64(coeff)]
			: [...emitGet(z), op.f64Mul, ...emitFloat64(coeff), op.f64Add],
	)
	const body = [
		...declaration,
		...emitGet(start),
		...emitSet(item),
		...emitLoop(
			[...emitGet(item), ...emitGet(end), op.i32GeS],
			[
				...emitGet(item),
				...emitGet(values),
				op.i32RemU,
				...emitSet(head),
				...emitGet(base),
				...emitGet(item),
				...emitGet(values),
				op.i32DivU,
				...emitGet(stride),
				op.i32Mul,
				op.i32Add,
				...emitGet(head),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitSet(atBeta),
				...emitGet(atBeta),
				...emitGet(values),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitSet(atAlpha),
				...emitGet(atBeta),
				...emitFloat64(1),
				...emitFloat64(1),
				...emitGet(atBeta),
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				op.f64Neg,
				op.call,
				...encodeUnsigned(expFn),
				op.f64Add,
				op.f64Div,
				op.f32DemoteF64,
				op.f32Store,
				2,
				0,
				...emitGet(atAlpha),
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				...emitGet(bias),
				...emitGet(head),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				op.f64Add,
				...emitSet(raised),
				...emitGet(raised),
				...emitFloat64(20),
				op.f64Gt,
				op.if,
				WASM_TYPES.empty,
				...emitGet(raised),
				...emitSet(softplus),
				op.else,
				...emitGet(raised),
				op.call,
				...encodeUnsigned(expFn),
				...emitSet(u),
				...emitGet(u),
				...emitFloat64(2 ** -54),
				op.f64Lt,
				op.if,
				WASM_TYPES.empty,
				...emitGet(u),
				...emitSet(softplus),
				op.else,
				...emitFloat64(1),
				...emitGet(u),
				op.f64Add,
				...emitSet(y),
				...emitGet(u),
				...emitFloat64(1),
				op.f64Lt,
				op.if,
				WASM_TYPES.empty,
				...emitFloat64(1),
				...emitGet(y),
				op.f64Sub,
				...emitGet(u),
				op.f64Add,
				...emitSet(c),
				op.else,
				...emitGet(u),
				...emitGet(y),
				op.f64Sub,
				...emitFloat64(1),
				op.f64Add,
				...emitSet(c),
				op.end,
				...emitGet(y),
				op.i64ReinterpretF64,
				...emitSet(bits),
				...emitGet(bits),
				...emitConstant(0x0006a09e),
				op.i64ExtendI32U,
				op.i64Const,
				...encodeUnsigned(32),
				op.i64Shl,
				...emitConstant(0x667f3bcd),
				op.i64ExtendI32U,
				op.i64Or,
				op.i64Add,
				op.i64Const,
				...encodeUnsigned(52),
				op.i64ShrU,
				op.i32WrapI64,
				...emitConstant(1023),
				op.i32Sub,
				...emitSet(k),
				...emitGet(bits),
				...emitGet(k),
				op.i64ExtendI32S,
				op.i64Const,
				...encodeUnsigned(52),
				op.i64Shl,
				op.i64Sub,
				op.f64ReinterpretI64,
				...emitSet(s),
				...emitGet(s),
				...emitFloat64(1),
				op.f64Sub,
				...emitGet(s),
				...emitFloat64(1),
				op.f64Add,
				op.f64Div,
				...emitSet(s),
				...emitGet(s),
				...emitGet(s),
				op.f64Mul,
				...emitSet(z),
				...emitGet(k),
				op.f64ConvertI32S,
				...emitFloat64(EXPONENTIAL_LN2_HIGH),
				op.f64Mul,
				...emitGet(k),
				op.f64ConvertI32S,
				...emitFloat64(EXPONENTIAL_LN2_LOW),
				op.f64Mul,
				...emitFloat64(2),
				...emitGet(s),
				op.f64Mul,
				...horner,
				...emitGet(z),
				op.f64Mul,
				...emitFloat64(1),
				op.f64Add,
				op.f64Mul,
				op.f64Add,
				...emitGet(c),
				...emitGet(y),
				op.f64Div,
				op.f64Add,
				op.f64Add,
				...emitSet(softplus),
				op.end,
				op.end,
				...emitGet(atAlpha),
				...emitGet(softplus),
				...emitGet(factor),
				...emitGet(head),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f64PromoteF32,
				op.f64Mul,
				op.call,
				...encodeUnsigned(expFn),
				op.f32DemoteF64,
				op.f32Store,
				2,
				0,
				...emitIncrement(item, 1),
			],
		),
		op.end,
	]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits the WASM `add(base, source, start, end)` export, adding 32-bit floats from `source` into
 * `base` in place across `[start, end)` using 4-wide SIMD with a scalar tail.
 *
 * @returns The length-prefixed WebAssembly function body
 *
 * @example
 * ```ts
 * emitAdd().length > 0 // true
 * ```
 */
export function emitAdd(): readonly number[] {
	const op = WASM_OPCODES
	const simd = WASM_SIMD
	const base = 0
	const source = 1
	const start = 2
	const end = 3
	const index = 4
	const declaration = encodeVector([[1, WASM_TYPES.i32]])
	const body = [
		...declaration,
		...emitGet(start),
		...emitSet(index),
		...emitLoop(
			[...emitOffset(index, 4), ...emitGet(end), op.i32GtS],
			[
				...emitGet(base),
				...emitGet(index),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitGet(base),
				...emitGet(index),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitLoad(),
				...emitGet(source),
				...emitGet(index),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitLoad(),
				...emitSimd(simd.add),
				...emitStore(),
				...emitIncrement(index, 4),
			],
		),
		...emitLoop(
			[...emitGet(index), ...emitGet(end), op.i32GeS],
			[
				...emitGet(base),
				...emitGet(index),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitGet(base),
				...emitGet(index),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				...emitGet(source),
				...emitGet(index),
				...emitConstant(2),
				op.i32Shl,
				op.i32Add,
				...emitAccess([op.f32Load], 2, 0),
				op.f32Add,
				op.f32Store,
				2,
				0,
				...emitIncrement(index, 1),
			],
		),
		op.end,
	]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Builds the bytes of the kernel module, whose `multiply`, `attend`, `gate`, `convolve`, `recur`,
 * `exponentiate`, `multiplyTranspose`, `normalize`, `rotate`, `unit`, `decay`, and `add` exports
 * run over the memory the module imports.
 *
 * @param strict - If `true`, emits strict-mode kernels; if `false`, emits fast-mode kernels
 * @param shared - If `true`, imports shared memory; if `false`, imports unshared memory
 * @param relaxedDot - If `true` in fast mode, emits `i32x4.relaxed_dot_i8x16_i7x16_add_s`
 * @returns The compiled WebAssembly module bytes
 *
 * @example
 * ```ts
 * WebAssembly.validate(buildKernel(true, false)) // true
 * ```
 */
export function buildKernel(
	strict: boolean,
	shared: boolean,
	relaxedDot = !strict,
): Uint8Array<ArrayBuffer> {
	const { i32, f64, function: form } = WASM_TYPES
	const types = encodeVector([
		[form, ...encodeVector(Array.from({ length: 9 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 13 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector([[f64]]), ...encodeVector([[f64]])],
		[form, ...encodeVector(Array.from({ length: 5 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 4 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 8 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 11 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 10 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 7 }, () => [i32])), ...encodeVector([])],
	])
	const limits = shared
		? [0x03, ...encodeUnsigned(0), ...encodeUnsigned(KERNEL_PAGES)]
		: [0x00, ...encodeUnsigned(0)]
	const memory = [...encodeName('env'), ...encodeName('memory'), 0x02, ...limits]
	const exponential = [...encodeName('env'), ...encodeName('exp'), 0x00, ...encodeUnsigned(2)]
	const first = strict ? 0 : 1
	// Strict: [0:multiply, 1:attend, 2:exponentiate, 3:gate, 4:mulBF16, 5:Q5_0, 6:Q8_0, 7:Q4_K, 8:Q6_K, 9:quantQ8_0, 10:quantQ8_K]
	// Fast:   [0:env.exp, 1:multiply, 2:attend, 3:gate, 4:mulBF16, 5:Q5_0, 6:Q8_0, 7:Q4_K, 8:Q6_K, 9:quantQ8_0, 10:quantQ8_K]
	const q8Index = 9
	const qkIndex = 10
	const blocks: ReadonlyArray<readonly [name: string, type: number, body: readonly number[]]> = [
		['multiplyBF16', 0, strict ? emitMultiply(true, true) : emitFastMultiply(true)],
		[
			'multiplyQ5_0',
			0,
			strict
				? emitBlockMultiply(GGUF_BLOCKS.Q5_0, computeActivationBytes('Q5_0', 32), emitQ5_0Block)
				: emitFastBlockMultiply('Q5_0', relaxedDot),
		],
		// WebAssembly Relaxed SIMD `i32x4.relaxed_dot_i8x16_i7x16_add_s` multiplies signed `i8`
		// activations by unsigned 7-bit (`0..127`) weights, so unsigned-code `Q5_0`/`Q4_K`/`Q6_K`
		// use `relaxedDot` while signed `i8` (`-128..127`) `Q8_0` weights keep `i32x4.dot_i16x8_s`.
		[
			'multiplyQ8_0',
			0,
			strict
				? emitBlockMultiply(GGUF_BLOCKS.Q8_0, computeActivationBytes('Q8_0', 32), emitQ8_0Block)
				: emitFastBlockMultiply('Q8_0', false),
		],
		[
			'multiplyQ4_K',
			0,
			strict
				? emitBlockMultiply(GGUF_BLOCKS.Q4_K, computeActivationBytes('Q4_K', 256), emitQ4_KBlock)
				: emitFastBlockMultiply('Q4_K', relaxedDot),
		],
		[
			'multiplyQ6_K',
			0,
			strict
				? emitBlockMultiply(GGUF_BLOCKS.Q6_K, computeActivationBytes('Q6_K', 256), emitQ6_KBlock)
				: emitFastBlockMultiply('Q6_K', relaxedDot),
		],
		['quantizeQ8_0', 4, emitQuantize(32, computeActivationBytes('Q8_0', 32), emitQ8_0Quantize())],
		['quantizeQ8_K', 4, emitQuantize(256, computeActivationBytes('Q4_K', 256), emitQ8_KQuantize())],
	]
	const extras: ReadonlyArray<readonly [name: string, type: number, body: readonly number[]]> = [
		['quantizeQ8_0Share', 3, emitQuantizeShare(32, computeActivationBytes('Q8_0', 32), q8Index)],
		['quantizeQ8_KShare', 3, emitQuantizeShare(256, computeActivationBytes('Q4_K', 256), qkIndex)],
		['multiplyTranspose', 0, emitMultiplyTranspose(strict, 'F32')],
		['multiplyTransposeBF16', 0, emitMultiplyTranspose(strict, 'BF16')],
		['multiplyTransposeQ5_0', 0, emitMultiplyTranspose(strict, 'Q5_0')],
		['multiplyTransposeQ8_0', 0, emitMultiplyTranspose(strict, 'Q8_0')],
		['multiplyTransposeQ4_K', 0, emitMultiplyTranspose(strict, 'Q4_K')],
		['multiplyTransposeQ6_K', 0, emitMultiplyTranspose(strict, 'Q6_K')],
		['normalize', 7, emitNormalize(strict)],
		['rotate', 0, emitRotate()],
		['unit', 5, emitUnit(strict)],
		['decay', 8, emitDecay(strict)],
		['add', 4, emitAdd()],
	]
	const defined: ReadonlyArray<readonly [name: string, type: number, body: readonly number[]]> =
		strict
			? [
					['multiply', 0, emitMultiply(true)],
					['attend', 1, emitAttend(true)],
					['exponentiate', 2, emitExponentiate()],
					['gate', 3, emitGate(true)],
					...blocks,
					['convolve', 5, emitConvolve(true)],
					['recur', 6, emitRecur()],
					['attendTile', 1, emitAttendTile(true)],
					...extras,
				]
			: [
					['multiply', 0, emitFastMultiply(false)],
					['attend', 1, emitAttend(false)],
					['gate', 3, emitGate(false)],
					...blocks,
					['convolve', 5, emitConvolve(false)],
					['recur', 6, emitRecur()],
					['attendTile', 1, emitAttendTile(false)],
					...extras,
				]
	const exports = encodeVector([
		...defined.map(([name], index) => [
			...encodeName(name),
			0x00,
			...encodeUnsigned(first + index),
		]),
		...(strict ? [] : [[...encodeName('exponentiate'), 0x00, ...encodeUnsigned(0)]]),
	])
	const bodies = defined.map(([, , body]) => body)
	const functions = defined.map(([, type]) => [type])
	return new Uint8Array([
		0x00,
		0x61,
		0x73,
		0x6d,
		0x01,
		0x00,
		0x00,
		0x00,
		...encodeSection(1, types),
		...encodeSection(2, encodeVector(strict ? [memory] : [memory, exponential])),
		...encodeSection(3, encodeVector(functions)),
		...encodeSection(7, exports),
		...encodeSection(10, encodeVector(bodies)),
	])
}

/**
 * Returns the exact power of two of an integer exponent from -1074 to 1023.
 *
 * @example
 * ```ts
 * computePower(-1) // 0.5
 * ```
 */
export function computePower(exponent: number): number {
	return EXPONENTIAL_POWERS[exponent + EXPONENTIAL_SUBNORMAL] ?? Number.NaN
}

/**
 * Computes e raised to a number from arithmetic alone, with the same bits on every host.
 *
 * @remarks
 * It splits the argument into a whole binary exponent `k`, rounded from `value / ln 2`, and a rest
 * `r = value - k ln 2` in fdlibm's two-part reduction, so `|r| <= ln 2 / 2`. It evaluates e^r by its
 * degree-13 Taylor polynomial in Horner form and scales by the exact power 2^k, carrying a
 * subnormal result through two exact steps. No host transcendental runs. The P2 probe read its error
 * against `Math.exp` at 2.2e-16 or less. NaN returns NaN, an argument above `EXPONENTIAL_OVERFLOW`
 * returns `Infinity`, and one below `EXPONENTIAL_UNDERFLOW` returns 0.
 *
 * @example
 * ```ts
 * exponentiate(0) // 1
 * Math.abs(exponentiate(1) - Math.E) < 1e-15 // true
 * ```
 */
export function exponentiate(value: number): number {
	if (Number.isNaN(value)) return value
	if (value > EXPONENTIAL_OVERFLOW) return Number.POSITIVE_INFINITY
	if (value < EXPONENTIAL_UNDERFLOW) return 0
	const whole = Math.floor(value * EXPONENTIAL_LOG2E + 0.5)
	const rest = value - whole * EXPONENTIAL_LN2_HIGH - whole * EXPONENTIAL_LN2_LOW
	const degree = EXPONENTIAL_TAYLOR.length - 1
	let polynomial = EXPONENTIAL_TAYLOR[degree] ?? Number.NaN
	for (let index = degree - 1; index >= 0; index -= 1) {
		polynomial = polynomial * rest + (EXPONENTIAL_TAYLOR[index] ?? Number.NaN)
	}
	if (whole > EXPONENTIAL_LARGEST) return polynomial * 2 * computePower(EXPONENTIAL_LARGEST)
	if (whole < EXPONENTIAL_SMALLEST) {
		return polynomial * computePower(whole + EXPONENTIAL_RESCUE) * computePower(-EXPONENTIAL_RESCUE)
	}
	return polynomial * computePower(whole)
}

/**
 * Computes the ids of the `count` highest logits, highest logit first, and lowest id first among
 * equal logits.
 *
 * @remarks
 * Every comparison is numeric, so `-0` equals `0`, `Infinity` sorts above every finite logit, and
 * `-Infinity` below. A count up to `SAMPLER_SELECTION_LIMIT` and below the logits' length selects in
 * one pass over the logits; a larger count sorts every id. A count above the length returns every
 * id. Thrown with the `ARGUMENT` code when `count` is not a positive integer. The logits hold no NaN;
 * the sampler refuses one before the call.
 *
 * @param logits - The score of each token, by id
 * @param count - The most ids to return
 * @returns The ids, in order
 *
 * @example
 * ```ts
 * computeTopK(new Float32Array([2, 1, 2, 3]), 3) // Uint32Array [3, 0, 2]
 * ```
 */
export function computeTopK(logits: Float32Array, count: number): Uint32Array {
	if (!isPositiveInteger(count)) {
		throw new InferError(
			`A top-k cut keeps a positive integer count of tokens; ${count} is not one.`,
			{
				code: 'ARGUMENT',
				context: { count },
			},
		)
	}
	if (count >= logits.length || count > SAMPLER_SELECTION_LIMIT) {
		return Uint32Array.from({ length: logits.length }, (_, index) => index)
			.sort((left, right) => {
				const first = logits[left] ?? Number.NaN
				const second = logits[right] ?? Number.NaN
				return first > second ? -1 : first < second ? 1 : left - right
			})
			.subarray(0, count)
	}
	let kept: readonly number[] = []
	for (let index = 0; index < logits.length; index += 1) {
		const value = logits[index] ?? Number.NaN
		const last = kept[count - 1]
		if (last === undefined || value > (logits[last] ?? Number.NaN)) {
			const found = kept.findIndex((id) => value > (logits[id] ?? Number.NaN))
			const place = found === -1 ? kept.length : found
			kept = [...kept.slice(0, place), index, ...kept.slice(place, count - 1)]
		}
	}
	return Uint32Array.from(kept)
}

/**
 * Computes the softmax of some tokens' logits divided by a temperature, in the order the ids are
 * listed.
 *
 * @remarks
 * Each mass is `exponentiate((logit - peak) / temperature)`, where `peak` is the highest listed
 * logit, and a logit equal to the peak takes a mass of exactly 1. The masses are summed in the
 * listed order and each is divided by that sum, so one input gives the same bits on every host. An
 * infinite logit reads as its limit: when the peak is `Infinity`, the tokens at `Infinity` share the
 * probability evenly and every other token takes 0; when every listed logit is `-Infinity`, they
 * share it evenly. No ids return an empty list.
 *
 * @param logits - The score of each token, by id
 * @param order - The ids of the tokens to weigh
 * @param temperature - The number each logit difference is divided by, above 0
 * @returns The probability of each listed token, in the listed order
 *
 * @example
 * ```ts
 * computeSoftmax(new Float32Array([0, 0, 5]), new Uint32Array([0, 1]), 1) // Float64Array [0.5, 0.5]
 * ```
 */
export function computeSoftmax(
	logits: Float32Array,
	order: Uint32Array,
	temperature: number,
): Float64Array {
	const peak = order.reduce(
		(highest, id) => Math.max(highest, logits[id] ?? Number.NaN),
		Number.NEGATIVE_INFINITY,
	)
	const masses = Float64Array.from(order, (id) => {
		const logit = logits[id] ?? Number.NaN
		return logit === peak ? 1 : exponentiate((logit - peak) / temperature)
	})
	const total = masses.reduce((sum, mass) => sum + mass, 0)
	return masses.map((mass) => mass / total)
}

/**
 * Computes the softmax mass of each score: e raised to the score less the highest score.
 *
 * @remarks
 * The peak is the highest score, and each mass is `exponentiate(score - peak)` if `strict` is
 * `true` and `Math.exp(score - peak)` if `false`, in double precision, so a strict call gives the
 * same bits on every host. A softmax divides each mass by the masses' sum: `Head` divides each
 * mass, and `attendRows` divides each weighted sum of values. Unlike `computeSoftmax`, it reads no
 * infinite score as its limit: a score of `Infinity` takes a NaN mass and every finite score a mass
 * of 0, and scores that are all `-Infinity` take NaN masses. No scores return an empty array.
 *
 * @param scores - The scores to weigh
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The mass of each score, in order
 *
 * @example
 * ```ts
 * computeMasses(Float64Array.of(2, 2, 0), true) // Float64Array [1, 1, 0.1353352832366127]
 * ```
 */
export function computeMasses(scores: Float64Array, strict: boolean): Float64Array {
	const peak = scores.reduce((most, score) => Math.max(most, score), Number.NEGATIVE_INFINITY)
	return scores.map((score) => (strict ? exponentiate(score - peak) : Math.exp(score - peak)))
}

/**
 * Computes how many of the ordered tokens a top-p cut keeps: the shortest run from the first whose
 * probability reaches the threshold, never fewer than one.
 *
 * @remarks
 * The probabilities are `computeSoftmax` over the listed tokens' unscaled logits, accumulated in the
 * listed order, and the token whose probability reaches the threshold is kept, as llama.cpp's
 * `top_p` sampler keeps it. A threshold of 1 or more keeps every token and computes no softmax. A
 * run whose sum falls short of the threshold by rounding keeps every token.
 *
 * @param logits - The score of each token, by id
 * @param order - The ids of the candidate tokens, highest logit first
 * @param threshold - The probability the kept tokens reach, above 0 and at most 1
 * @returns The count of leading ids kept
 *
 * @example
 * ```ts
 * computeTopP(new Float32Array([0, 0, 0, 0]), new Uint32Array([0, 1, 2, 3]), 0.5) // 2
 * ```
 */
export function computeTopP(logits: Float32Array, order: Uint32Array, threshold: number): number {
	if (threshold >= 1) return order.length
	const probabilities = computeSoftmax(logits, order, 1)
	let total = 0
	for (let index = 0; index < probabilities.length; index += 1) {
		total += probabilities[index] ?? 0
		if (total >= threshold) return index + 1
	}
	return probabilities.length
}

/**
 * Computes how many of the ordered tokens a min-p cut keeps: every leading token whose unscaled
 * softmax probability is at least `threshold` times the highest token's probability, always
 * keeping at least one token.
 *
 * @remarks
 * A threshold of `0` or fewer than two candidates keeps every listed token without computing a
 * softmax. Because `order` descends by logit, the first token carries the peak probability and the
 * first candidate below `threshold * peak` ends the kept prefix.
 *
 * @param logits - The score of each token, by id
 * @param order - The ids of the candidate tokens, highest logit first
 * @param threshold - The minimum relative probability floor, from 0 through 1
 * @returns The count of leading ids kept
 *
 * @example
 * ```ts
 * computeMinP(new Float32Array([4, 2, 0]), new Uint32Array([0, 1, 2]), 0.1) // 2
 * ```
 */
export function computeMinP(logits: Float32Array, order: Uint32Array, threshold: number): number {
	if (threshold <= 0 || order.length <= 1) return order.length
	const probabilities = computeSoftmax(logits, order, 1)
	const cutoff = threshold * (probabilities[0] ?? 0)
	for (let index = 1; index < probabilities.length; index += 1) {
		if ((probabilities[index] ?? 0) < cutoff) return index
	}
	return probabilities.length
}

/**
 * Computes which position a draw lands on: the first whose running sum of probabilities passes the
 * value times the probabilities' whole sum.
 *
 * @remarks
 * The running sum and the whole sum add the same probabilities in the same order, so a value from 0
 * up to but not including 1 always lands, and never on a probability of 0. Returns -1 when no
 * position is reached: the list is empty, every probability is 0, or the value is not below 1.
 *
 * @param probabilities - The probability of each position, in draw order
 * @param value - A draw from 0 up to but not including 1
 * @returns The drawn position, or -1
 *
 * @example
 * ```ts
 * computeDraw(new Float64Array([0.5, 0.25, 0.25]), 0.6) // 1
 * ```
 */
export function computeDraw(probabilities: Float64Array, value: number): number {
	const target = value * probabilities.reduce((sum, probability) => sum + probability, 0)
	let total = 0
	for (let index = 0; index < probabilities.length; index += 1) {
		total += probabilities[index] ?? 0
		if (total > target) return index
	}
	return -1
}

/**
 * Refuses sampler options outside their ranges with the `ARGUMENT` code, naming every faulty option
 * in one refusal.
 *
 * @remarks
 * An absent option passes. `temperature` passes `isTemperature`, `topK` passes `isPositiveInteger`,
 * `topP` passes `isTopP`, `presence` is a finite number, as llama.cpp refuses any other
 * `penalty_present`, and `seed` passes `isSeed`. The error's `context` holds each faulty option
 * under its key, and the message names each one's value, or its type when it is not a number.
 *
 * @param options - The sampler's options
 *
 * @example
 * ```ts
 * checkSamplerOptions({ temperature: -1, seed: 7 }) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkSamplerOptions(options: SamplerOptions): void {
	const { temperature, topK, topP, minP, presence, frequency, repeat, window, bias, seed } = options
	checkFaults(
		[
			[
				{ temperature },
				temperature === undefined || isTemperature(temperature),
				`temperature is ${renderNumber(temperature)}, not a finite number of at least 0`,
			],
			[
				{ topK },
				topK === undefined || isPositiveInteger(topK),
				`topK is ${renderNumber(topK)}, not a positive integer`,
			],
			[
				{ topP },
				topP === undefined || isTopP(topP),
				`topP is ${renderNumber(topP)}, not a number above 0 and at most 1`,
			],
			[
				{ minP },
				minP === undefined || isMinP(minP),
				`minP is ${renderNumber(minP)}, not a finite number from 0 through 1`,
			],
			[
				{ presence },
				presence === undefined || Number.isFinite(presence),
				`presence is ${renderNumber(presence)}, not a finite number`,
			],
			[
				{ frequency },
				frequency === undefined || Number.isFinite(frequency),
				`frequency is ${renderNumber(frequency)}, not a finite number`,
			],
			[
				{ repeat },
				repeat === undefined || isPositiveNumber(repeat),
				`repeat is ${renderNumber(repeat)}, not a finite number above 0`,
			],
			[
				{ window },
				window === undefined || (isNonNegativeInteger(window) && isSafeInteger(window)),
				`window is ${renderNumber(window)}, not a non-negative integer`,
			],
			[
				{ bias },
				bias === undefined || isLogitBias(bias),
				'bias is not a plain record mapping non-negative integer token ids to finite numbers or -Infinity',
			],
			[
				{ seed },
				seed === undefined || isSeed(seed),
				`seed is ${renderNumber(seed)}, not an integer from 0 to ${SEED_LIMIT}`,
			],
		],
		(named) => `A sampler refuses its options: ${named}.`,
	)
}

/**
 * Computes the dot product of two runs of a 32-bit float view, summed in double precision from 0 in
 * index order.
 *
 * @remarks
 * Each product multiplies the element of the `left` run by the element of the `right` run, in that
 * order, and an index past the view reads as 0. The reference kernels `multiplyRows` and
 * `attendRows` read every row product through it, so their sums keep one order.
 *
 * @param view - The elements
 * @param left - The first element of one run
 * @param right - The first element of the other run
 * @param length - The number of elements in each run
 * @returns The sum, in double precision
 *
 * @example
 * ```ts
 * computeDot(Float32Array.of(1, 2, 3, 4), 0, 2, 2) // 11
 * ```
 */
export function computeDot(
	view: Float32Array,
	left: number,
	right: number,
	length: number,
): number {
	let sum = 0
	for (let index = 0; index < length; index += 1) {
		sum += (view[left + index] ?? 0) * (view[right + index] ?? 0)
	}
	return sum
}

/**
 * Runs the TypeScript reference matrix multiply over a share of weight rows, writing each result
 * into the WebAssembly memory.
 *
 * @remarks
 * The exactness oracle of the WebAssembly `multiply` export, and the kernel where the host refuses
 * SIMD. It takes the export's arguments: byte addresses into the memory, then `rows`, `columns`,
 * `count`, `stride`, and the share's `[start, end)` rows. It writes `output[t * stride + r]`, the
 * sum over the columns of `weight[r, c] * input[t, c]` for `F32` weights, accumulated in double
 * precision and stored in single precision.
 *
 * @example
 * ```ts
 * multiplyRows(memory, ...buildMultiplyArguments(context, command), 0, command.rows)
 * ```
 */
export function multiplyRows(
	memory: WebAssembly.Memory,
	weights: number,
	input: number,
	output: number,
	// The export's row count, which the share's bounds already carry.
	_rows: number,
	columns: number,
	count: number,
	stride: number,
	start: number,
	end: number,
): void {
	const view = new Float32Array(memory.buffer)
	const matrix = weights / 4
	const source = input / 4
	const target = output / 4
	for (let token = 0; token < count; token += 1) {
		const vector = source + token * columns
		for (let row = start; row < end; row += 1) {
			view[target + token * stride + row] = computeDot(
				view,
				matrix + row * columns,
				vector,
				columns,
			)
		}
	}
}

/**
 * Runs the TypeScript reference matrix multiply over a share of BF16 weight rows, writing each
 * result into the WebAssembly memory.
 *
 * @remarks
 * The exactness oracle of the WebAssembly `multiplyBF16` export, and the kernel where the host
 * refuses SIMD. It takes the export's arguments: byte addresses into the memory, then `rows`,
 * `columns`, `count`, `stride`, and the share's `[start, end)` rows. Each weight row widens as
 * `widenTensor` widens BF16, which is exact, and each output `output[t * stride + r]` is summed in
 * double precision from 0 in column order and stored in single precision, as `multiplyRows` sums
 * the widened weights.
 *
 * @example
 * ```ts
 * multiplyBF16Rows(memory, ...buildMultiplyArguments(context, command), 0, command.rows)
 * ```
 */
export function multiplyBF16Rows(
	memory: WebAssembly.Memory,
	weights: number,
	input: number,
	output: number,
	// The export's row count, which the share's bounds already carry.
	_rows: number,
	columns: number,
	count: number,
	stride: number,
	start: number,
	end: number,
): void {
	const view = new Float32Array(memory.buffer)
	const source = input / 4
	const target = output / 4
	const pitch = columns * GGUF_BLOCKS.BF16.bytes
	for (let row = start; row < end; row += 1) {
		const weight = widenTensor(new Uint8Array(memory.buffer, weights + row * pitch, pitch), 'BF16')
		for (let token = 0; token < count; token += 1) {
			const vector = source + token * columns
			let sum = 0
			for (let index = 0; index < columns; index += 1) {
				sum += (weight[index] ?? 0) * (view[vector + index] ?? 0)
			}
			view[target + token * stride + row] = sum
		}
	}
}

/**
 * Counts the bytes one activation row of a multiply takes, for the format its weights keep.
 *
 * @remarks
 * `F32` activations take 4 bytes a value. A quantized row holds one signed byte a value, then one
 * single-precision scale a block, then, for `Q8_K`, eight 16-bit sums a block, one per 32 values:
 * 36 bytes per 32 values for `Q8_0` and 276 per 256 for `Q8_K`. `ACTIVATION_FORMATS` names the
 * activation format of each weight format.
 *
 * @param format - The weight format
 * @param columns - The values the row holds, a whole number of activation blocks
 * @returns The bytes
 *
 * @example
 * ```ts
 * computeActivationBytes('Q4_K', 256) // 276
 * ```
 */
export function computeActivationBytes(format: WeightFormat, columns: number): number {
	const activation = ACTIVATION_FORMATS[format]
	if (activation === 'F32') return 4 * columns
	return activation === 'Q8_0' ? columns + columns / 8 : columns + (5 * columns) / 64
}

/**
 * Rounds a number to the nearest half-precision value, ties to even, from its exponent alone.
 *
 * @remarks
 * It reads the value's binary exponent, takes the half-precision quantum at that exponent (at least
 * the subnormal quantum, 2^-24), and rounds the value's multiple of the quantum. A magnitude of
 * 65,520 or more rounds to the infinity of its sign. Zero, an infinity, and NaN return unchanged.
 * It is the oracle of `emitRoundHalf`, from another mechanism than ggml's bit arithmetic.
 *
 * @example
 * ```ts
 * roundHalf(1 + 2 ** -11) // 1, a tie that rounds to the even neighbour
 * ```
 */
export function roundHalf(value: number): number {
	const magnitude = Math.abs(value)
	if (magnitude === 0 || !Number.isFinite(value)) return value
	if (magnitude >= 65_520) return Math.sign(value) * Number.POSITIVE_INFINITY
	const estimate = Math.floor(Math.log2(magnitude))
	const exponent =
		2 ** estimate > magnitude
			? estimate - 1
			: 2 ** (estimate + 1) <= magnitude
				? estimate + 1
				: estimate
	const quantum = 2 ** (Math.max(exponent, -14) - 10)
	const scaled = magnitude / quantum
	const floor = Math.floor(scaled)
	const fraction = scaled - floor
	const whole = fraction > 0.5 || (fraction === 0.5 && floor % 2 === 1) ? floor + 1 : floor
	return Math.sign(value) * whole * quantum
}

/**
 * Rounds a number half away from zero, as C's `roundf` rounds.
 *
 * @example
 * ```ts
 * roundAway(-2.5) // -3
 * ```
 */
export function roundAway(value: number): number {
	return Math.sign(value) * Math.floor(Math.abs(value) + 0.5)
}

/**
 * Rounds a single-precision value to the nearest integer, ties to even, as llama.cpp's
 * `nearest_int` rounds: by adding and subtracting 1.5 × 2^23 in single precision.
 *
 * @remarks
 * It holds for magnitudes below 2^22, which every quantizer step stays within.
 *
 * @example
 * ```ts
 * roundEven(2.5) // 2
 * ```
 */
export function roundEven(value: number): number {
	return Math.fround(value + 12_582_912) - 12_582_912
}

/**
 * Reads bits of a deflate stream, the first bit in the lowest place, reading every bit past the
 * stream's end as zero.
 *
 * @param bytes - The deflate stream
 * @param position - The bit to start at, counted from the stream's first byte
 * @param count - The bits to read, at most 24
 * @returns The bits read
 *
 * @example
 * ```ts
 * peekInflateBits(Uint8Array.of(0b1011_0100), 2, 3) // 5
 * ```
 */
export function peekInflateBits(bytes: Uint8Array, position: number, count: number): number {
	const index = Math.floor(position / 8)
	const word =
		((bytes[index] ?? 0) |
			((bytes[index + 1] ?? 0) << 8) |
			((bytes[index + 2] ?? 0) << 16) |
			((bytes[index + 3] ?? 0) << 24)) >>>
		0
	return (word >>> (position % 8)) & ((1 << count) - 1)
}

/**
 * Reads bits of a deflate stream, the first bit in the lowest place, as `peekInflateBits` reads them.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the bits run past the stream's end.
 *
 * @param bytes - The deflate stream
 * @param position - The bit to start at
 * @param count - The bits to read, at most 24
 * @returns The bits read
 *
 * @example
 * ```ts
 * readInflateBits(Uint8Array.of(0b1011_0100), 6, 2) // 2
 * ```
 */
export function readInflateBits(bytes: Uint8Array, position: number, count: number): number {
	if (position + count > bytes.length * 8) {
		throw new InferError(
			`The deflate stream ends inside a block: it holds ${bytes.length * 8} bits, and the block reads to bit ${position + count}.`,
			{ code: 'FORMAT', context: { position, count, length: bytes.length } },
		)
	}
	return peekInflateBits(bytes, position, count)
}

/**
 * Builds the decoding table of one canonical Huffman code from its code lengths, as RFC 1951 § 3.2.2
 * assigns the codes and `stb_image`'s `stbi__zbuild_huffman` admits them.
 *
 * @remarks
 * The table holds `2 ** n` entries, `n` the longest length (at least 1), indexed by the next `n` bits
 * of the stream read as `peekInflateBits` reads them. Each entry holds `symbol << 4 | length`, and 0
 * where no code begins with those bits, as an incomplete code leaves. A length of 0 gives its symbol no
 * code. Thrown with the `FORMAT` code when the lengths hold more codes of one length than the code
 * space admits.
 *
 * @param lengths - Each symbol's code length, from 0 to 15
 * @returns The decoding table
 *
 * @example
 * ```ts
 * buildInflateTable([1, 2, 2]) // Int32Array [1, 18, 1, 34]: symbol 0 on bit 0, symbols 1 and 2 on 01 and 11
 * ```
 */
export function buildInflateTable(lengths: ArrayLike<number>): Int32Array {
	const sizes = Array.from(lengths)
	const counts = Array.from({ length: 16 }, (_, bits) =>
		bits === 0 ? 0 : sizes.filter((size) => size === bits).length,
	)
	const firsts = new Int32Array(16)
	for (let bits = 2; bits < 16; bits += 1) {
		firsts[bits] = ((firsts[bits - 1] ?? 0) + (counts[bits - 1] ?? 0)) << 1
	}
	const crowded = counts.findIndex(
		(count, bits) => count > 0 && (firsts[bits] ?? 0) + count > 1 << bits,
	)
	if (crowded !== -1) {
		throw new InferError(
			`The deflate stream's code lengths give ${counts[crowded] ?? 0} codes of length ${crowded}, more than a prefix code holds.`,
			{ code: 'FORMAT', context: { length: crowded, count: counts[crowded] ?? 0 } },
		)
	}
	const order = sizes
		.flatMap((size, symbol) => (size > 0 ? [symbol] : []))
		.sort((left, right) => (sizes[left] ?? 0) - (sizes[right] ?? 0))
	const table = new Int32Array(1 << Math.max(1, ...sizes))
	for (let rank = 0; rank < order.length; rank += 1) {
		const symbol = order[rank] ?? 0
		const bits = sizes[symbol] ?? 0
		const code =
			(firsts[bits] ?? 0) + rank - counts.slice(0, bits).reduce((sum, count) => sum + count, 0)
		const pairs = ((code & 0xaaaa) >>> 1) | ((code & 0x5555) << 1)
		const nibbles = ((pairs & 0xcccc) >>> 2) | ((pairs & 0x3333) << 2)
		const octets = ((nibbles & 0xf0f0) >>> 4) | ((nibbles & 0x0f0f) << 4)
		const reversed = (((octets & 0xff00) >>> 8) | ((octets & 0x00ff) << 8)) >>> (16 - bits)
		for (let slot = reversed; slot < table.length; slot += 1 << bits) {
			table[slot] = (symbol << 4) | bits
		}
	}
	return table
}

/**
 * Reads the next Huffman-coded symbol of a deflate stream through its decoding table.
 *
 * @remarks
 * Returns the table's entry, `symbol << 4 | length`, so the caller advances by `entry & 15` bits.
 * Thrown with the `FORMAT` code when no code of the table begins at the position, or when the code
 * runs past the stream's end.
 *
 * @param bytes - The deflate stream
 * @param position - The bit the code begins at
 * @param table - The code's decoding table, from `buildInflateTable`
 * @returns The symbol and its code length
 *
 * @example
 * ```ts
 * readInflateSymbol(Uint8Array.of(0b01), 0, buildInflateTable([1, 2, 2])) // 18: symbol 1, 2 bits
 * ```
 */
export function readInflateSymbol(bytes: Uint8Array, position: number, table: Int32Array): number {
	const entry = table[peekInflateBits(bytes, position, 31 - Math.clz32(table.length))] ?? 0
	if ((entry & 15) === 0) {
		throw new InferError(
			`The deflate stream holds a code its Huffman table does not define, at bit ${position}.`,
			{ code: 'FORMAT', context: { position } },
		)
	}
	if (position + (entry & 15) > bytes.length * 8) {
		throw new InferError(
			`The deflate stream ends inside a code: it holds ${bytes.length * 8} bits, and the code reads to bit ${position + (entry & 15)}.`,
			{ code: 'FORMAT', context: { position, length: bytes.length } },
		)
	}
	return entry
}

/**
 * Builds a buffer that holds a deflate output's first bytes and room for more.
 *
 * @remarks
 * Returns the buffer itself when it has room for `need` bytes after `length`, and otherwise a copy
 * of its first `length` bytes in a buffer at least twice as long.
 *
 * @param output - The output so far
 * @param length - The bytes of the output written
 * @param need - The bytes the next write takes
 * @returns A buffer with room for the write
 *
 * @example
 * ```ts
 * growInflateOutput(new Uint8Array(4), 4, 1).length // 8
 * ```
 */
export function growInflateOutput(output: Uint8Array, length: number, need: number): Uint8Array {
	if (length + need <= output.length) return output
	const grown = new Uint8Array(Math.max(output.length * 2, length + need))
	grown.set(output.subarray(0, length))
	return grown
}

/**
 * Inflates one stored deflate block, after its three header bits, as RFC 1951 § 3.2.4 lays it out.
 *
 * @remarks
 * The block skips to the next byte, reads its length and the length's complement, and copies that
 * many bytes. Thrown with the `FORMAT` code when the complement does not match or the block runs
 * past the stream's end.
 *
 * @param bytes - The deflate stream
 * @param position - The bit after the block's header
 * @param history - The output of the blocks before it
 * @returns The bit after the block and the output with the block's bytes appended
 *
 * @example
 * ```ts
 * inflateStored(Uint8Array.of(1, 2, 0, 0xfd, 0xff, 7, 9), 3, new Uint8Array(0)) // [56, Uint8Array [7, 9]]
 * ```
 */
export function inflateStored(
	bytes: Uint8Array,
	position: number,
	history: Uint8Array,
): readonly [position: number, output: Uint8Array] {
	const start = Math.ceil(position / 8)
	const size = readInflateBits(bytes, start * 8, 16)
	const check = readInflateBits(bytes, start * 8 + 16, 16)
	if (check !== (size ^ 0xffff)) {
		throw new InferError(
			`The deflate stream's stored block gives length ${size} and complement ${check}, which do not match.`,
			{ code: 'FORMAT', context: { size, check } },
		)
	}
	const end = start + 4 + size
	if (end > bytes.length) {
		throw new InferError(
			`The deflate stream's stored block holds ${size} bytes and runs past the stream's ${bytes.length} bytes.`,
			{ code: 'FORMAT', context: { size, length: bytes.length } },
		)
	}
	const output = new Uint8Array(history.length + size)
	output.set(history)
	output.set(bytes.subarray(start + 4, end), history.length)
	return [end * 8, output]
}

/**
 * Reads a dynamic deflate block's code tables, after its three header bits, as RFC 1951 § 3.2.7 lays
 * them out and `stb_image`'s `stbi__compute_huffman_codes` admits them.
 *
 * @remarks
 * It admits up to 288 literal and length codes and 32 distance codes, as `stb_image` does, and
 * refuses a symbol the block then decodes past 285 or 29. Thrown with the `FORMAT` code for a
 * repeat with no length before it, repeats past the tables' length, or code lengths no prefix code
 * holds.
 *
 * @param bytes - The deflate stream
 * @param position - The bit after the block's header
 * @returns The bit after the tables and the literal and distance decoding tables
 *
 * @example
 * ```ts
 * const [start, literals, distances] = readInflateTables(stream, 3)
 * ```
 */
export function readInflateTables(
	bytes: Uint8Array,
	position: number,
): readonly [position: number, literals: Int32Array, distances: Int32Array] {
	const literalCount = readInflateBits(bytes, position, 5) + 257
	const distanceCount = readInflateBits(bytes, position + 5, 5) + 1
	const codeCount = readInflateBits(bytes, position + 10, 4) + 4
	const codes = buildInflateTable(
		Array.from({ length: 19 }, (_, symbol) => {
			const rank = PNG_CODE_ORDER.findIndex((entry) => entry === symbol)
			return rank < codeCount ? readInflateBits(bytes, position + 14 + rank * 3, 3) : 0
		}),
	)
	const total = literalCount + distanceCount
	const lengths = new Uint8Array(total)
	let cursor = position + 14 + codeCount * 3
	let filled = 0
	for (let step = 0; step < total; step += 1) {
		const entry = readInflateSymbol(bytes, cursor, codes)
		const symbol = entry >>> 4
		cursor += entry & 15
		if (symbol < 16) {
			lengths[filled] = symbol
			filled += 1
		} else {
			const extra = symbol === 16 ? 2 : symbol === 17 ? 3 : 7
			const repeat = (symbol === 18 ? 11 : 3) + readInflateBits(bytes, cursor, extra)
			cursor += extra
			if ((symbol === 16 && filled === 0) || filled + repeat > total) {
				throw new InferError(
					`The deflate stream's code lengths repeat ${repeat} times at length ${filled} of ${total}, ${filled === 0 ? 'with no length before them' : 'past the tables'}.`,
					{ code: 'FORMAT', context: { filled, repeat, total } },
				)
			}
			const value = symbol === 16 ? (lengths[filled - 1] ?? 0) : 0
			for (let index = 0; index < repeat; index += 1) {
				lengths[filled + index] = value
			}
			filled += repeat
		}
		if (filled === total) {
			return [
				cursor,
				buildInflateTable(lengths.subarray(0, literalCount)),
				buildInflateTable(lengths.subarray(literalCount)),
			]
		}
	}
	throw new InferError('The deflate stream ends its code lengths short of its tables.', {
		code: 'FORMAT',
		context: { filled, total },
	})
}

/**
 * Inflates one Huffman-coded deflate block, from its first code to its end-of-block code, as RFC
 * 1951 § 3.2.5 lays it out.
 *
 * @remarks
 * Thrown with the `FORMAT` code for a length symbol of 286 or 287, a distance symbol of 30 or 31, a
 * distance past the output's start, a code its table does not define, or a block that runs past the
 * stream's end. The block stops after the code that brings the output to `limit` bytes or more,
 * a copy's last byte included, and reads no code after it.
 *
 * @param bytes - The deflate stream
 * @param position - The bit of the block's first code
 * @param literals - The literal and length decoding table
 * @param distances - The distance decoding table
 * @param history - The output of the blocks before it
 * @param limit - The output bytes after which the block stops. Default: no limit
 * @returns The bit after the last code read and the output with the block's bytes appended
 *
 * @example
 * ```ts
 * const [after, output] = inflateBlock(stream, start, literals, distances, history)
 * ```
 */
export function inflateBlock(
	bytes: Uint8Array,
	position: number,
	literals: Int32Array,
	distances: Int32Array,
	history: Uint8Array,
	limit = Number.POSITIVE_INFINITY,
): readonly [position: number, output: Uint8Array] {
	let cursor = position
	let output = growInflateOutput(history, history.length, Math.max(1024, history.length))
	let end = history.length
	const steps = bytes.length * 8 - position
	for (let step = 0; step <= steps; step += 1) {
		if (end >= limit) return [cursor, output.subarray(0, end)]
		const entry = readInflateSymbol(bytes, cursor, literals)
		const symbol = entry >>> 4
		cursor += entry & 15
		if (symbol === 256) return [cursor, output.subarray(0, end)]
		if (symbol < 256) {
			output = growInflateOutput(output, end, 1)
			output[end] = symbol
			end += 1
		} else {
			const [base, extra] = PNG_LENGTH_CODES[symbol - 257] ?? [0, -1]
			if (base === undefined || extra === undefined || extra < 0) {
				throw new InferError(`The deflate stream holds length symbol ${symbol}, past 285.`, {
					code: 'FORMAT',
					context: { symbol, position: cursor },
				})
			}
			const size = base + readInflateBits(bytes, cursor, extra)
			cursor += extra
			const code = readInflateSymbol(bytes, cursor, distances)
			cursor += code & 15
			const [start, more] = PNG_DISTANCE_CODES[code >>> 4] ?? [0, -1]
			if (start === undefined || more === undefined || more < 0) {
				throw new InferError(`The deflate stream holds distance symbol ${code >>> 4}, past 29.`, {
					code: 'FORMAT',
					context: { symbol: code >>> 4, position: cursor },
				})
			}
			const distance = start + readInflateBits(bytes, cursor, more)
			cursor += more
			if (distance > end) {
				throw new InferError(
					`The deflate stream copies from ${distance} bytes back, past the ${end} bytes it has written.`,
					{ code: 'FORMAT', context: { distance, written: end } },
				)
			}
			output = growInflateOutput(output, end, size)
			for (let index = 0; index < size; index += 1) {
				output[end + index] = output[end + index - distance] ?? 0
			}
			end += size
		}
	}
	throw new InferError('The deflate stream ends inside a block, before its end-of-block code.', {
		code: 'FORMAT',
		context: { position: cursor },
	})
}

/**
 * Inflates a raw deflate stream, as RFC 1951 defines it and `stb_image`'s `stbi__parse_zlib` reads
 * it.
 *
 * @remarks
 * It reads blocks up to the one marked final and ignores the bytes after it. Stored, fixed-code, and
 * dynamic-code blocks are read; a block of the reserved type is refused. Thrown with the `FORMAT` code
 * for any malformed or truncated block, as `inflateStored`, `readInflateTables`, and `inflateBlock`
 * state. A stream whose bits run out is refused, where `stb_image` reads a few such streams on as
 * zeros. Under a `limit`, it stops at the code or block that brings the output to `limit` bytes,
 * returns the first `limit` bytes, and reads, and so refuses, nothing after that point.
 *
 * @param bytes - The raw deflate stream
 * @param limit - The most bytes to inflate. Default: no limit
 * @returns The inflated bytes, at most `limit` of them
 *
 * @example
 * ```ts
 * inflateRaw(Uint8Array.of(1, 2, 0, 0xfd, 0xff, 7, 9)) // Uint8Array [7, 9]
 * ```
 */
export function inflateRaw(bytes: Uint8Array, limit = Number.POSITIVE_INFINITY): Uint8Array {
	let position = 0
	let output: Uint8Array = new Uint8Array(0)
	for (let block = 0; block <= bytes.length * 8; block += 1) {
		const final = readInflateBits(bytes, position, 1)
		const encoding = readInflateBits(bytes, position + 1, 2)
		if (encoding === 3) {
			throw new InferError(
				`The deflate stream holds a block of the reserved type 3, at bit ${position}.`,
				{
					code: 'FORMAT',
					context: { position },
				},
			)
		}
		if (encoding === 0) {
			const [after, inflated] = inflateStored(bytes, position + 3, output)
			position = after
			output = inflated
		} else if (encoding === 1) {
			const [after, inflated] = inflateBlock(
				bytes,
				position + 3,
				buildInflateTable(
					Array.from({ length: 288 }, (_, symbol) =>
						symbol < 144 ? 8 : symbol < 256 ? 9 : symbol < 280 ? 7 : 8,
					),
				),
				buildInflateTable(Array.from({ length: 32 }, () => 5)),
				output,
				limit,
			)
			position = after
			output = inflated
		} else {
			const [start, literals, distances] = readInflateTables(bytes, position + 3)
			const [after, inflated] = inflateBlock(bytes, start, literals, distances, output, limit)
			position = after
			output = inflated
		}
		if (final === 1 || output.length >= limit) return output.slice(0, limit)
	}
	throw new InferError('The deflate stream holds no final block.', {
		code: 'FORMAT',
		context: { length: bytes.length },
	})
}

/**
 * Inflates a zlib stream, as RFC 1950 wraps a deflate stream and `stb_image`'s
 * `stbi__parse_zlib_header` admits it.
 *
 * @remarks
 * The header's two bytes must form a multiple of 31, name compression method 8, and set no preset
 * dictionary; the window size is not checked, and neither is the Adler-32 checksum after the deflate
 * stream, as `stb_image` checks neither. Thrown with the `FORMAT` code for a header it refuses and for
 * a deflate stream `inflateRaw` refuses under the same `limit`.
 *
 * @param bytes - The zlib stream
 * @param limit - The most bytes to inflate, as `inflateRaw` states it. Default: no limit
 * @returns The inflated bytes, at most `limit` of them
 *
 * @example
 * ```ts
 * inflate(Uint8Array.of(0x78, 0x01, 1, 2, 0, 0xfd, 0xff, 7, 9)) // Uint8Array [7, 9]
 * ```
 */
export function inflate(bytes: Uint8Array, limit = Number.POSITIVE_INFINITY): Uint8Array {
	const method = bytes[0] ?? 0
	const flags = bytes[1] ?? 0
	if (
		bytes.length <= 2 ||
		(method * 256 + flags) % 31 !== 0 ||
		(flags & 32) !== 0 ||
		(method & 15) !== 8
	) {
		throw new InferError(
			`The zlib stream opens with bytes ${method} and ${flags}; a PNG's image data opens with a zlib header for method 8, a multiple of 31, with no preset dictionary.`,
			{ code: 'FORMAT', context: { method, flags, length: bytes.length } },
		)
	}
	return inflateRaw(bytes.subarray(2), limit)
}

/**
 * Reads a PNG file's chunks up to its `IEND` chunk: each chunk's type, the offset of its data, and
 * its data's length.
 *
 * @remarks
 * Every chunk before `IEND` must hold its length, type, data, and checksum; `IEND` needs only its
 * length and type, and the bytes after it are not read, as `stb_image` reads them. Checksums are not
 * verified. Thrown with the `FORMAT` code when the file does not open with `PNG_SIGNATURE`, or ends
 * before its `IEND` chunk.
 *
 * @param bytes - The PNG file's bytes
 * @returns The chunks, in file order, `IEND` last
 *
 * @example
 * ```ts
 * readPNGChunks(file)[0] // ['IHDR', 16, 13]
 * ```
 */
export function readPNGChunks(
	bytes: Uint8Array,
): ReadonlyArray<readonly [type: string, offset: number, length: number]> {
	if (bytes.length < 8 || PNG_SIGNATURE.some((byte, index) => bytes[index] !== byte)) {
		throw new InferError('The image does not open with the PNG signature.', {
			code: 'FORMAT',
			context: { length: bytes.length },
		})
	}
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	const chunks: Array<readonly [type: string, offset: number, length: number]> = []
	let offset = 8
	for (let index = 0; index < bytes.length; index += 1) {
		if (offset + 8 > bytes.length) break
		const length = view.getUint32(offset)
		const type = String.fromCharCode(...bytes.subarray(offset + 4, offset + 8))
		chunks.push([type, offset + 8, length])
		if (type === 'IEND') return chunks
		if (offset + 12 + length > bytes.length) {
			throw new InferError(
				`The PNG file's ${quoteFaultText(type)} chunk at byte ${offset} holds ${length} bytes and runs past the file's ${bytes.length} bytes.`,
				{ code: 'FORMAT', context: { type, offset, length } },
			)
		}
		offset += 12 + length
	}
	throw new InferError(`The PNG file ends at byte ${bytes.length}, before its IEND chunk.`, {
		code: 'FORMAT',
		context: { length: bytes.length },
	})
}

/**
 * Reads a PNG file's `IHDR` chunk, as `stb_image`'s `stbi__parse_png_file` admits it.
 *
 * @remarks
 * Thrown with the `FORMAT` code, naming every fault in one refusal, for a chunk length other than 13,
 * a side of 0 or past `PNG_DIMENSION_LIMIT`, a bit depth other than 1, 2, 4, 8, or 16, a colour type
 * other than 0, 2, 3, 4, or 6, a 16-bit palette, a depth under 8 outside gray and palette, a
 * compression, filter, or interlace method PNG does not define, and rows of more samples than
 * `PNG_SAMPLE_LIMIT` admits, a palette counted at 4 samples a pixel.
 *
 * @param bytes - The PNG file's bytes
 * @param offset - The byte the chunk's data begins at
 * @param length - The chunk's data length
 * @returns The header
 *
 * @example
 * ```ts
 * readPNGHeader(file, 16, 13) // { width: 13, height: 11, depth: 8, color: 2, interlaced: false }
 * ```
 */
export function readPNGHeader(bytes: Uint8Array, offset: number, length: number): PNGHeader {
	if (length !== 13 || offset + 13 > bytes.length) {
		throw new InferError(`The PNG file's IHDR chunk holds ${length} bytes, not 13.`, {
			code: 'FORMAT',
			context: { offset, length },
		})
	}
	const view = new DataView(bytes.buffer, bytes.byteOffset + offset, 13)
	const width = view.getUint32(0)
	const height = view.getUint32(4)
	const depth = view.getUint8(8)
	const color = view.getUint8(9)
	const compression = view.getUint8(10)
	const filter = view.getUint8(11)
	const interlace = view.getUint8(12)
	const channels = color === 3 ? 4 : (PNG_CHANNELS[color] ?? 0)
	const rows: ReadonlyArray<readonly [valid: boolean, fault: string]> = [
		[
			width > 0 && width <= PNG_DIMENSION_LIMIT,
			`its width is ${width}, not 1 to ${PNG_DIMENSION_LIMIT}`,
		],
		[
			height > 0 && height <= PNG_DIMENSION_LIMIT,
			`its height is ${height}, not 1 to ${PNG_DIMENSION_LIMIT}`,
		],
		[[1, 2, 4, 8, 16].includes(depth), `its bit depth is ${depth}, not 1, 2, 4, 8, or 16`],
		[[0, 2, 3, 4, 6].includes(color), `its colour type is ${color}, not 0, 2, 3, 4, or 6`],
		[!(color === 3 && depth === 16), 'its palette indices are 16 bits, which PNG does not define'],
		[
			depth >= 8 || color === 0 || color === 3,
			`its depth ${depth} stands only for gray or palette, and its colour type is ${color}`,
		],
		[compression === 0, `its compression method is ${compression}, not 0`],
		[filter === 0, `its filter method is ${filter}, not 0`],
		[interlace <= 1, `its interlace method is ${interlace}, not 0 or 1`],
		[
			width === 0 ||
				channels === 0 ||
				Math.floor(Math.floor(PNG_SAMPLE_LIMIT / width) / channels) >= height,
			`its ${width} by ${height} pixels of ${channels} samples pass ${PNG_SAMPLE_LIMIT} samples`,
		],
	]
	const faults = rows.filter(([valid]) => !valid).map(([, fault]) => fault)
	if (faults.length > 0) {
		throw new InferError(`The PNG file's IHDR chunk is refused: ${faults.join('; ')}.`, {
			code: 'FORMAT',
			context: { width, height, depth, color, compression, filter, interlace },
		})
	}
	return { width, height, depth, color, interlaced: interlace === 1 }
}

/**
 * Reads what a PNG file's chunks hold for its pixels, admitting the chunk order `stb_image`'s
 * `stbi__parse_png_file` admits.
 *
 * @remarks
 * Apple's `CgBI` chunk may stand anywhere and marks the image data as raw deflate. Every other chunk
 * follows one `IHDR`. A `PLTE` holds at most 256 entries of three bytes, and a palette image's `IDAT`
 * follows one. A `tRNS` precedes the first `IDAT` that holds data; a palette's holds at most one value
 * per entry, and a gray or colour image's holds one 16-bit value per channel, refused beside an alpha
 * channel. At least one `IDAT` holds data. Another chunk whose first letter is uppercase is refused,
 * and one whose first letter is lowercase is skipped. Thrown with the `FORMAT` code for each refusal,
 * and as `readPNGChunks` and `readPNGHeader` state.
 *
 * @param bytes - The PNG file's bytes
 * @returns The header, the palette, the joined image data, and whether that data is a zlib stream
 *
 * @example
 * ```ts
 * readPNGFile(file).header.color // 3
 * ```
 */
export function readPNGFile(bytes: Uint8Array): PNGFile {
	const chunks = readPNGChunks(bytes)
	const ordered = chunks.filter(([type]) => type !== 'CgBI')
	const first = ordered.at(0)
	if (first === undefined || first[0] !== 'IHDR') {
		throw new InferError(
			`The PNG file opens with a ${quoteFaultText(first?.[0] ?? '')} chunk, not IHDR.`,
			{ code: 'FORMAT', context: { type: first?.[0] } },
		)
	}
	const header = readPNGHeader(bytes, first[1], first[2])
	const indexed = header.color === 3
	const channels = PNG_CHANNELS[header.color] ?? 0
	const filled = ordered.findIndex(([type, , length]) => type === 'IDAT' && length > 0)
	const entries = ordered.map(
		(_, index) => (ordered.slice(0, index).findLast(([type]) => type === 'PLTE')?.[2] ?? 0) / 3,
	)
	const faults = ordered.flatMap(([type, offset, length], index): readonly string[] => {
		const palette = entries[index] ?? 0
		if (type === 'IHDR') return index === 0 ? [] : [`a second IHDR chunk at byte ${offset}`]
		if (type === 'PLTE') {
			return length <= 768 && length % 3 === 0
				? []
				: [`a PLTE chunk of ${length} bytes, not a multiple of 3 up to 768`]
		}
		if (type === 'tRNS') {
			if (filled !== -1 && index > filled) return ['a tRNS chunk after the image data']
			if (indexed) {
				return palette === 0
					? ['a tRNS chunk before the PLTE chunk']
					: length > palette
						? [`a tRNS chunk of ${length} values for ${palette} palette entries`]
						: []
			}
			return channels % 2 === 0
				? ['a tRNS chunk beside an alpha channel']
				: length !== channels * 2
					? [`a tRNS chunk of ${length} bytes for ${channels} channels of 2 bytes`]
					: []
		}
		if (type === 'IDAT') {
			return indexed && palette === 0
				? ['palette image data before any PLTE entry']
				: length > PNG_SAMPLE_LIMIT
					? [`an IDAT chunk of ${length} bytes, past ${PNG_SAMPLE_LIMIT}`]
					: []
		}
		if (type === 'IEND') return filled === -1 ? ['no IDAT chunk that holds image data'] : []
		return (type.charCodeAt(0) & 32) === 0
			? [`an unknown critical chunk ${quoteFaultText(type)}`]
			: []
	})
	if (faults.length > 0) {
		throw new InferError(`The PNG file's chunks are refused: ${faults.join('; ')}.`, {
			code: 'FORMAT',
			context: { faults },
		})
	}
	const palettes = ordered.filter(([type]) => type === 'PLTE')
	const palette = Uint8Array.from({ length: 768 }, (_, index) => {
		const source = palettes.findLast(([, , length]) => length / 3 > Math.floor(index / 3))
		return source === undefined ? 0 : (bytes[source[1] + index] ?? 0)
	})
	const parts = ordered.filter(([type]) => type === 'IDAT')
	const data = new Uint8Array(parts.reduce((sum, [, , length]) => sum + length, 0))
	let written = 0
	for (let index = 0; index < parts.length; index += 1) {
		const [, offset, length] = parts[index] ?? ['IDAT', 0, 0]
		data.set(bytes.subarray(offset, offset + length), written)
		written += length
	}
	return { header, palette, data, wrapped: !chunks.some(([type]) => type === 'CgBI') }
}

/**
 * Computes the value a PNG filter predicts for one byte from its neighbours, as the PNG
 * specification's filter types 0 to 4 define it.
 *
 * @param filter - The filter type: 0 none, 1 sub, 2 up, 3 average, 4 Paeth
 * @param left - The byte one pixel to the left, or 0 at the row's start
 * @param up - The byte above, or 0 on the first row
 * @param corner - The byte above and one pixel to the left, or 0 where either is absent
 * @returns The predicted byte, from 0 to 255
 *
 * @example
 * ```ts
 * predictPNG(3, 10, 21, 0) // 15
 * ```
 */
export function predictPNG(filter: number, left: number, up: number, corner: number): number {
	if (filter === 1) return left
	if (filter === 2) return up
	if (filter === 3) return (left + up) >> 1
	if (filter !== 4) return 0
	const estimate = left + up - corner
	const toLeft = Math.abs(estimate - left)
	const toUp = Math.abs(estimate - up)
	const toCorner = Math.abs(estimate - corner)
	return toLeft <= toUp && toLeft <= toCorner ? left : toUp <= toCorner ? up : corner
}

/**
 * Reverses the filters of a PNG image's rows: each row's filter-type byte, then its filtered bytes.
 *
 * @remarks
 * Every row reads the row before it as its prior row, the first reading zeros, as `stb_image` does.
 * Thrown with the `FORMAT` code for a filter type past 4.
 *
 * @param data - The inflated image data
 * @param offset - The byte the first row's filter type sits at
 * @param rows - The number of rows
 * @param stride - The bytes of one row after its filter type
 * @param step - The bytes one pixel spans, 1 for a depth under 8
 * @returns The rows' bytes with the filter types removed
 *
 * @example
 * ```ts
 * unfilterPNG(Uint8Array.of(1, 5, 1, 2, 3, 1), 0, 2, 2, 1) // Uint8Array [5, 6, 8, 7]
 * ```
 */
export function unfilterPNG(
	data: Uint8Array,
	offset: number,
	rows: number,
	stride: number,
	step: number,
): Uint8Array {
	const output = new Uint8Array(rows * stride)
	for (let index = 0; index < output.length; index += 1) {
		const column = index % stride
		const row = (index - column) / stride
		const source = offset + row * (stride + 1)
		const filter = data[source] ?? 0
		if (filter > 4) {
			throw new InferError(`The PNG image's row ${row} names filter type ${filter}, past 4.`, {
				code: 'FORMAT',
				context: { row, filter },
			})
		}
		const left = column >= step ? (output[index - step] ?? 0) : 0
		const up = row > 0 ? (output[index - stride] ?? 0) : 0
		const corner = row > 0 && column >= step ? (output[index - stride - step] ?? 0) : 0
		output[index] = ((data[source + 1 + column] ?? 0) + predictPNG(filter, left, up, corner)) & 255
	}
	return output
}

/**
 * Reads one sample of an unfiltered PNG row as `stb_image` keeps it in 8 bits: a 16-bit sample's
 * high byte, an 8-bit sample, or the unscaled value of a sample under 8 bits.
 *
 * @param row - The unfiltered rows
 * @param offset - The byte the row begins at
 * @param index - The sample's index in the row
 * @param depth - The bits per sample
 * @returns The sample
 *
 * @example
 * ```ts
 * readPNGSample(Uint8Array.of(0b1101_0010), 0, 1, 2) // 1
 * ```
 */
export function readPNGSample(
	row: Uint8Array,
	offset: number,
	index: number,
	depth: number,
): number {
	if (depth === 16) return row[offset + index * 2] ?? 0
	if (depth === 8) return row[offset + index] ?? 0
	const bit = index * depth
	return ((row[offset + Math.floor(bit / 8)] ?? 0) >> (8 - depth - (bit % 8))) & ((1 << depth) - 1)
}

/**
 * Reads one PNG image's or interlace pass's unfiltered rows into red, green, and blue samples, as
 * `stb_image` loads a PNG for 3 channels.
 *
 * @remarks
 * A gray sample is copied to the three channels, a gray sample under 8 bits scaled by
 * `PNG_DEPTH_SCALES`, a palette index replaced by its entry, and alpha dropped with no compositing.
 *
 * @param rows - The unfiltered rows, from `unfilterPNG`
 * @param columns - The pixels in a row
 * @param height - The rows
 * @param stride - The bytes of one row
 * @param file - The file's header and palette
 * @returns The samples, row by row
 *
 * @example
 * ```ts
 * readPNGPixels(Uint8Array.of(7), 1, 1, 1, file) // Uint8Array [7, 7, 7] for an 8-bit gray file
 * ```
 */
export function readPNGPixels(
	rows: Uint8Array,
	columns: number,
	height: number,
	stride: number,
	file: PNGFile,
): Uint8Array {
	const { depth, color } = file.header
	const scale = depth < 8 && color === 0 ? (PNG_DEPTH_SCALES[depth] ?? 1) : 1
	const step = PNG_CHANNELS[color] ?? 1
	const pixels = new Uint8Array(columns * height * 3)
	for (let index = 0; index < pixels.length; index += 1) {
		const channel = index % 3
		const pixel = (index - channel) / 3
		const column = pixel % columns
		const start = ((pixel - column) / columns) * stride
		pixels[index] =
			color === 3
				? (file.palette[readPNGSample(rows, start, column, depth) * 3 + channel] ?? 0)
				: color === 0 || color === 4
					? readPNGSample(rows, start, column * step, depth) * scale
					: readPNGSample(rows, start, column * step + channel, depth)
	}
	return pixels
}

/**
 * Decodes a PNG file to 8-bit red, green, and blue samples, as llama.cpp's `stb_image` loads it for 3
 * channels.
 *
 * @remarks
 * It admits every variant `stb_image` 2.32 admits: bit depths 1, 2, 4, 8, and 16, gray, gray with
 * alpha, colour, colour with alpha, and palette images, Adam7 interlace, every filter type, and
 * Apple's `CgBI` variant, whose bytes it keeps as stored. It keeps a 16-bit sample's high byte with no
 * rounding, copies gray to each channel, and drops alpha, `tRNS` included, with no compositing; it
 * reads no EXIF orientation, gamma, or colour profile, and no checksum. Decompressed data past the
 * image is ignored: the inflate stops at the bytes the header needs and reads nothing after them,
 * and the data's length is checked before the samples are allocated. Thrown with the `FORMAT` code
 * for every refusal `readPNGFile`, `inflate`, and `unfilterPNG` state, and for image data short of
 * the image.
 *
 * @param bytes - The PNG file's bytes
 * @returns The decoded image
 *
 * @example
 * ```ts
 * decodePNG(file) // { width: 13, height: 11, samples: Uint8Array(429) }
 * ```
 */
export function decodePNG(bytes: Uint8Array): Raster {
	const file = readPNGFile(bytes)
	const { width, height, depth, color, interlaced } = file.header
	const channels = PNG_CHANNELS[color] ?? 1
	const passes: ReadonlyArray<readonly number[]> = interlaced ? PNG_ADAM7 : [[0, 0, 1, 1]]
	const layouts = passes.map(([left = 0, top = 0, across = 1, down = 1]) => {
		const columns = Math.floor((width - left + across - 1) / across)
		const rows = Math.floor((height - top + down - 1) / down)
		const stride = Math.ceil((channels * columns * depth) / 8)
		const size = columns > 0 && rows > 0 ? (stride + 1) * rows : 0
		return { left, top, across, down, columns, rows, stride, size }
	})
	// Each pass's end in the inflated data, so the last is the bytes the image needs.
	const ends = layouts.map((_, pass) =>
		layouts.slice(0, pass + 1).reduce((sum, { size }) => sum + size, 0),
	)
	const need = ends.at(-1) ?? 0
	const data = file.wrapped ? inflate(file.data, need) : inflateRaw(file.data, need)
	const short = ends.find((end) => end > data.length)
	if (short !== undefined) {
		throw new InferError(
			`The PNG image data holds ${data.length} bytes, short of the ${short} its ${width} by ${height} pixels take.`,
			{ code: 'FORMAT', context: { length: data.length, needed: short } },
		)
	}
	const samples = new Uint8Array(width * height * 3)
	for (const [
		pass,
		{ left, top, across, down, columns, rows, stride, size },
	] of layouts.entries()) {
		const offset = (ends[pass] ?? 0) - size
		const pixels =
			size === 0
				? new Uint8Array(0)
				: readPNGPixels(
						unfilterPNG(data, offset, rows, stride, depth < 8 ? 1 : (channels * depth) / 8),
						columns,
						rows,
						stride,
						file,
					)
		for (let index = 0; index < pixels.length; index += 1) {
			const pixel = Math.floor(index / 3)
			const x = left + (pixel % columns) * across
			const y = top + Math.floor(pixel / columns) * down
			samples[(y * width + x) * 3 + (index % 3)] = pixels[index] ?? 0
		}
	}
	return { width, height, samples }
}

/**
 * Computes the size an image is prepared at and its token grid, as llama.cpp's
 * `calc_size_preserved_ratio` computes them for a Qwen vision projector, in single precision.
 *
 * @remarks
 * Each side rounds half to even to a multiple of `patch * merge`, at least one multiple. When the area
 * passes `IMAGE_TOKEN_CEILING` tokens, each side scales by `1 / √(area / limit)` and floors to a
 * multiple, at least one; when it falls short of `IMAGE_TOKEN_FLOOR` tokens, each side scales by
 * `√(limit / area)` and ceils to a multiple. Thrown with the `ARGUMENT` code, naming every fault in one
 * refusal, for a side or a projector `patch` or `merge` that is not a positive integer.
 *
 * @param width - The source width in pixels
 * @param height - The source height in pixels
 * @param projector - The projector, whose `patch` and `merge` fix the multiple
 * @returns The prepared size and its token grid
 *
 * @example
 * ```ts
 * computeImageGrid(800, 600, projector) // { width: 800, height: 608, columns: 25, rows: 19 }
 * ```
 */
export function computeImageGrid(width: number, height: number, projector: Projector): ImageGrid {
	checkFaults(
		[
			[
				{ width },
				isPositiveInteger(width),
				`its width is ${renderNumber(width)}, not a positive integer`,
			],
			[
				{ height },
				isPositiveInteger(height),
				`its height is ${renderNumber(height)}, not a positive integer`,
			],
			[
				{ patch: projector.patch },
				isPositiveInteger(projector.patch),
				`its projector's patch is ${renderNumber(projector.patch)}, not a positive integer`,
			],
			[
				{ merge: projector.merge },
				isPositiveInteger(projector.merge),
				`its projector's merge is ${renderNumber(projector.merge)}, not a positive integer`,
			],
		],
		(named) => `An image grid is refused: ${named}.`,
	)
	const align = projector.patch * projector.merge
	const factor = Math.fround(align)
	const sides = [width, height]
	const [roundedWidth = align, roundedHeight = align] = sides.map((side) => {
		const quotient = Math.fround(Math.fround(side) / factor)
		const nearest = Math.round(quotient)
		const even = nearest - quotient === 0.5 && nearest % 2 !== 0 ? nearest - 1 : nearest
		return Math.max(align, even * align)
	})
	const area = Math.fround(Math.fround(height) * Math.fround(width))
	const ceiling = IMAGE_TOKEN_CEILING * align * align
	const floor = IMAGE_TOKEN_FLOOR * align * align
	const [preparedWidth = align, preparedHeight = align] =
		roundedWidth * roundedHeight > ceiling
			? sides.map((side) => {
					const beta = Math.fround(Math.sqrt(Math.fround(area / Math.fround(ceiling))))
					return Math.max(
						align,
						Math.floor(Math.fround(Math.fround(Math.fround(side) / beta) / factor)) * align,
					)
				})
			: roundedWidth * roundedHeight < floor
				? sides.map((side) => {
						const beta = Math.fround(Math.sqrt(Math.fround(Math.fround(floor) / area)))
						return Math.ceil(Math.fround(Math.fround(Math.fround(side) * beta) / factor)) * align
					})
				: [roundedWidth, roundedHeight]
	return {
		width: preparedWidth,
		height: preparedHeight,
		columns: preparedWidth / align,
		rows: preparedHeight / align,
	}
}

/**
 * Computes the fixed-point weights of one bicubic resampling pass, as llama.cpp's Pillow-style
 * `precompute_weights` computes them for its bicubic filter.
 *
 * @remarks
 * For output position `x`: `scale = input / output`, `f = max(1, scale)`, the support is `2 * f`, and
 * the source positions run from `trunc(center - support + 0.5)` to `trunc(center + support + 0.5)`,
 * clamped to the input, `center = (x + 0.5) * scale`. Each weight is the cubic with `a = -0.5` at
 * `(i - center + 0.5) / f`, normalized to sum to 1 in double precision, then scaled by
 * 2^`RESAMPLE_PRECISION` and truncated after adding 0.5 with the weight's sign. Thrown with the
 * `ARGUMENT` code for a length that is not a positive integer.
 *
 * @param input - The input length
 * @param output - The output length
 * @returns The pass's weights
 *
 * @example
 * ```ts
 * computeBicubicWeights(4, 2).weights.subarray(0, 4) // Int32Array [1923834, 1923834, 502623, -155987]
 * ```
 */
export function computeBicubicWeights(input: number, output: number): ResampleKernel {
	checkFaults(
		[
			[
				{ input },
				isPositiveInteger(input),
				`its input is ${renderNumber(input)}, not a positive integer`,
			],
			[
				{ output },
				isPositiveInteger(output),
				`its output is ${renderNumber(output)}, not a positive integer`,
			],
		],
		(named) => `A resampling pass is refused: ${named}.`,
	)
	const scale = input / output
	const filterscale = Math.max(1, scale)
	const support = 2 * filterscale
	const size = Math.ceil(support) * 2 + 1
	const bounds = new Int32Array(output * 2)
	const weights = new Int32Array(output * size)
	for (let index = 0; index < output; index += 1) {
		const center = (index + 0.5) * scale
		const first = Math.max(0, Math.trunc(center - support + 0.5))
		const count = Math.min(input, Math.trunc(center + support + 0.5)) - first
		const raw = Array.from({ length: count }, (_, position) => {
			const distance = Math.abs((position + first - center + 0.5) * (1 / filterscale))
			return distance < 1
				? (1.5 * distance - 2.5) * distance * distance + 1
				: distance < 2
					? (((distance - 5) * distance + 8) * distance - 4) * -0.5
					: 0
		})
		const total = raw.reduce((sum, weight) => sum + weight, 0)
		bounds[index * 2] = first
		bounds[index * 2 + 1] = count
		for (let position = 0; position < count; position += 1) {
			const weight = total === 0 ? (raw[position] ?? 0) : (raw[position] ?? 0) / total
			weights[index * size + position] = Math.trunc(
				weight * 2 ** RESAMPLE_PRECISION + (weight < 0 ? -0.5 : 0.5),
			)
		}
	}
	return { size, bounds, weights }
}

/**
 * Computes one resampled 8-bit sample: the fixed-point sum of its source samples times their weights,
 * from half a unit, shifted back by `RESAMPLE_PRECISION` bits and clamped to 0 through 255.
 *
 * @param samples - The source samples
 * @param start - The first source sample's index
 * @param step - The distance between source samples
 * @param weights - The weights
 * @param offset - The first weight's index
 * @param count - The number of source samples
 * @returns The sample
 *
 * @example
 * ```ts
 * computeResampleValue(Uint8Array.of(10, 20), 0, 1, Int32Array.of(2 ** 21, 2 ** 21), 0, 2) // 15
 * ```
 */
export function computeResampleValue(
	samples: Uint8Array,
	start: number,
	step: number,
	weights: Int32Array,
	offset: number,
	count: number,
): number {
	let total = 2 ** (RESAMPLE_PRECISION - 1)
	for (let index = 0; index < count; index += 1) {
		total += (samples[start + index * step] ?? 0) * (weights[offset + index] ?? 0)
	}
	return Math.min(255, Math.max(0, total >> RESAMPLE_PRECISION))
}

/**
 * Resamples an image to another width, keeping its height, as llama.cpp's horizontal bicubic pass
 * does.
 *
 * @param raster - The image
 * @param width - The width to resample to
 * @returns The resampled image
 *
 * @example
 * ```ts
 * resampleWidth({ width: 4, height: 1, samples }, 2).width // 2
 * ```
 */
export function resampleWidth(raster: Raster, width: number): Raster {
	const kernel = computeBicubicWeights(raster.width, width)
	const samples = new Uint8Array(width * raster.height * 3)
	for (let index = 0; index < samples.length; index += 1) {
		const channel = index % 3
		const pixel = (index - channel) / 3
		const column = pixel % width
		const row = (pixel - column) / width
		samples[index] = computeResampleValue(
			raster.samples,
			(row * raster.width + (kernel.bounds[column * 2] ?? 0)) * 3 + channel,
			3,
			kernel.weights,
			column * kernel.size,
			kernel.bounds[column * 2 + 1] ?? 0,
		)
	}
	return { width, height: raster.height, samples }
}

/**
 * Resamples an image to another height, keeping its width, as llama.cpp's vertical bicubic pass
 * does.
 *
 * @param raster - The image
 * @param height - The height to resample to
 * @returns The resampled image
 *
 * @example
 * ```ts
 * resampleHeight({ width: 1, height: 4, samples }, 2).height // 2
 * ```
 */
export function resampleHeight(raster: Raster, height: number): Raster {
	const kernel = computeBicubicWeights(raster.height, height)
	const stride = raster.width * 3
	const samples = new Uint8Array(stride * height)
	for (let index = 0; index < samples.length; index += 1) {
		const element = index % stride
		const row = (index - element) / stride
		samples[index] = computeResampleValue(
			raster.samples,
			(kernel.bounds[row * 2] ?? 0) * stride + element,
			stride,
			kernel.weights,
			row * kernel.size,
			kernel.bounds[row * 2 + 1] ?? 0,
		)
	}
	return { width: raster.width, height, samples }
}

/**
 * Refuses an image whose sides are not positive integers or whose samples do not number three per
 * pixel, with the `ARGUMENT` code, naming every fault in one refusal.
 *
 * @param raster - The image
 *
 * @example
 * ```ts
 * checkRaster({ width: 1, height: 1, samples: new Uint8Array(2) }) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkRaster(raster: Raster): void {
	checkFaults(
		[
			[
				{ width: raster.width },
				isPositiveInteger(raster.width),
				`its width is ${renderNumber(raster.width)}, not a positive integer`,
			],
			[
				{ height: raster.height },
				isPositiveInteger(raster.height),
				`its height is ${renderNumber(raster.height)}, not a positive integer`,
			],
			[
				{ samples: raster.samples.length },
				raster.samples.length === raster.width * raster.height * 3,
				`it holds ${raster.samples.length} samples, not 3 for each of its ${raster.width} by ${raster.height} pixels`,
			],
		],
		(named) => `An image is refused: ${named}.`,
	)
}

/**
 * Resizes an image, as llama.cpp's `img_tool::resize` does for a Qwen vision projector: a copy at
 * the same size, else a bicubic pass along each side that changes, width first, with 8-bit samples
 * between the passes.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code, as `checkRaster` states, for a target side that is not a positive
 * integer, and for a changed size with a side past `RESAMPLE_LIMIT`, as llama.cpp refuses it.
 *
 * @param raster - The image
 * @param width - The width to resize to
 * @param height - The height to resize to
 * @returns The resized image
 *
 * @example
 * ```ts
 * resizeRaster({ width: 4, height: 1, samples }, 2, 1) // the horizontal pass alone
 * ```
 */
export function resizeRaster(raster: Raster, width: number, height: number): Raster {
	checkRaster(raster)
	checkFaults(
		[
			[
				{ width },
				isPositiveInteger(width),
				`its width is ${renderNumber(width)}, not a positive integer`,
			],
			[
				{ height },
				isPositiveInteger(height),
				`its height is ${renderNumber(height)}, not a positive integer`,
			],
		],
		(named) => `A resize is refused: ${named}.`,
	)
	if (width === raster.width && height === raster.height) {
		return { width, height, samples: raster.samples.slice() }
	}
	if (width > RESAMPLE_LIMIT || height > RESAMPLE_LIMIT) {
		throw new InferError(
			`A resize to ${width} by ${height} pixels is refused: each side is at most ${RESAMPLE_LIMIT}.`,
			{ code: 'ARGUMENT', context: { width, height } },
		)
	}
	const wide = width === raster.width ? raster : resampleWidth(raster, width)
	return height === raster.height ? wide : resampleHeight(wide, height)
}

/**
 * Normalizes an image's samples for a vision encoder, as llama.cpp does: each sample divided by 255,
 * less its channel's mean, divided by its channel's scale, every step in single precision.
 *
 * @remarks
 * Writes three planes, red, then green, then blue, each row by row. Thrown with the `ARGUMENT` code,
 * as `checkRaster` states, and for a projector whose `mean` or `scale` does not hold three numbers.
 *
 * @param raster - The image
 * @param projector - The projector, whose `mean` and `scale` normalize each channel
 * @returns The normalized samples
 *
 * @example
 * ```ts
 * normalizeRaster({ width: 1, height: 1, samples: Uint8Array.of(0, 128, 255) }, projector) // Float32Array [-1, 0.003921628, 1]
 * ```
 */
export function normalizeRaster(raster: Raster, projector: Projector): Float32Array {
	checkRaster(raster)
	checkFaults(
		[
			[
				{ mean: projector.mean.length },
				projector.mean.length === 3 && projector.mean.every((value) => isNumber(value)),
				`its projector's mean holds ${projector.mean.length} values, not 3 numbers`,
			],
			[
				{ scale: projector.scale.length },
				projector.scale.length === 3 && projector.scale.every((value) => isNumber(value)),
				`its projector's scale holds ${projector.scale.length} values, not 3 numbers`,
			],
		],
		(named) => `A normalization is refused: ${named}.`,
	)
	const plane = raster.width * raster.height
	const values = new Float32Array(plane * 3)
	for (let index = 0; index < values.length; index += 1) {
		const channel = Math.floor(index / plane)
		const sample = Math.fround((raster.samples[(index - channel * plane) * 3 + channel] ?? 0) / 255)
		values[index] = Math.fround(
			Math.fround(sample - Math.fround(projector.mean[channel] ?? 0)) /
				Math.fround(projector.scale[channel] ?? 1),
		)
	}
	return values
}

/**
 * Prepares a decoded image for a vision encoder, as Ollama's llama.cpp path does: its size and token
 * grid by `computeImageGrid`, the resize by `resizeRaster`, and the normalization by
 * `normalizeRaster`.
 *
 * @remarks
 * An image already at its grid's size skips the resize and normalizes its own samples, with no copy
 * of them, which is what `resizeRaster` returns for that size. Thrown with the `ARGUMENT` code, as
 * those three state.
 *
 * @param raster - The decoded image
 * @param projector - The projector the image is prepared for
 * @returns The prepared image
 *
 * @example
 * ```ts
 * prepareImage(decodePNG(file), projector).grid // { width: 640, height: 480, columns: 20, rows: 15 }
 * ```
 */
export function prepareImage(raster: Raster, projector: Projector): ImageTensor {
	checkRaster(raster)
	const grid = computeImageGrid(raster.width, raster.height, projector)
	const exact = grid.width === raster.width && grid.height === raster.height
	const prepared = exact ? raster : resizeRaster(raster, grid.width, grid.height)
	return { grid, values: normalizeRaster(prepared, projector) }
}

/**
 * Quantizes one activation row to `Q8_0`, as llama.cpp's `quantize_row_q8_0_ref` does, in the row
 * layout the kernel's `quantizeQ8_0` export writes.
 *
 * @remarks
 * Each 32 values take the scale `d = amax / 127` and the quants `roundf(value * (1 / d))`, a zero
 * `d` giving zero quants. The row holds the quants, then each block's scale rounded to half
 * precision and stored as a single-precision value, every step rounded to single precision. A block
 * whose nonzero largest magnitude is below about 3.7e-37 makes `1 / d` overflow to infinity; that
 * cast is outside llama.cpp's defined behavior, and the quants take the compiled kernel's
 * saturating narrow, +127 for an infinity and -128 for its negative.
 *
 * @param view - The values
 * @param offset - The element of the row's first value
 * @param columns - The values the row holds, a multiple of 32
 * @returns A fresh row of `computeActivationBytes('Q8_0', columns)` bytes
 *
 * @example
 * ```ts
 * quantizeQ8_0Row(new Float32Array(32).fill(1), 0, 32)[0] // 127
 * ```
 */
export function quantizeQ8_0Row(
	view: Float32Array,
	offset: number,
	columns: number,
): Uint8Array<ArrayBuffer> {
	const steps = Float32Array.from(
		{ length: columns / 32 },
		(_, block) =>
			view
				.subarray(offset + 32 * block, offset + 32 * block + 32)
				.reduce((peak, value) => Math.max(peak, Math.abs(value)), 0) / 127,
	)
	const inverses = steps.map((step) => (step === 0 ? 0 : 1 / step))
	const quants = Int8Array.from({ length: columns }, (_, index) =>
		Math.max(
			-128,
			Math.min(
				127,
				roundAway(
					Math.fround((view[offset + index] ?? 0) * (inverses[Math.floor(index / 32)] ?? 0)),
				),
			),
		),
	)
	const scales = steps.map((step) => roundHalf(step))
	return Uint8Array.from([...new Uint8Array(quants.buffer), ...new Uint8Array(scales.buffer)])
}

/**
 * Quantizes one activation row to `Q8_K`, as llama.cpp's `quantize_row_q8_K_ref` does, in the row
 * layout the kernel's `quantizeQ8_K` export writes.
 *
 * @remarks
 * Each 256 values take `iscale = -127 / max`, where `max` is the first value of the largest
 * magnitude, the quants `min(127, nearest_int(iscale * value))`, and the scale `1 / iscale`; a block
 * whose largest magnitude is below 1e-30 takes a zero scale and zero quants. The row holds the
 * quants, then each block's single-precision scale, then each run of 32 quants' sum as a 16-bit
 * integer, every step rounded to single precision.
 *
 * @param view - The values
 * @param offset - The element of the row's first value
 * @param columns - The values the row holds, a multiple of 256
 * @returns A fresh row of `computeActivationBytes('Q4_K', columns)` bytes
 *
 * @example
 * ```ts
 * quantizeQ8_KRow(new Float32Array(256).fill(1), 0, 256)[0] // 129, the quant -127 as a byte
 * ```
 */
export function quantizeQ8_KRow(
	view: Float32Array,
	offset: number,
	columns: number,
): Uint8Array<ArrayBuffer> {
	const floor = Math.fround(1e-30)
	const tops = Float32Array.from({ length: columns / 256 }, (_, block) =>
		view
			.subarray(offset + 256 * block, offset + 256 * block + 256)
			.reduce((peak, value) => (Math.abs(value) > Math.abs(peak) ? value : peak), 0),
	)
	const inverses = tops.map((top) => (Math.abs(top) < floor ? 0 : -127 / top))
	const quants = Int8Array.from({ length: columns }, (_, index) =>
		Math.min(
			127,
			roundEven(
				Math.fround((view[offset + index] ?? 0) * (inverses[Math.floor(index / 256)] ?? 0)),
			),
		),
	)
	const scales = tops.map((top, block) => (Math.abs(top) < floor ? 0 : 1 / (inverses[block] ?? 0)))
	const sums = Int16Array.from({ length: columns / 32 }, (_, run) =>
		quants.subarray(32 * run, 32 * run + 32).reduce((total, quant) => total + quant, 0),
	)
	return Uint8Array.from([
		...new Uint8Array(quants.buffer),
		...new Uint8Array(scales.buffer),
		...new Uint8Array(sums.buffer),
	])
}

/**
 * Sums a block's integer products into one lane, the lane `i32x4.dot_i16x8_s` gives them: the
 * products of elements `i` with `floor((i mod 8) / 2)` equal to the lane, exactly.
 *
 * @param count - The elements of the block, a multiple of 8
 * @param lane - The lane, from 0 to 3
 * @param product - The integer product of the element at an index
 * @returns The lane's exact sum
 *
 * @example
 * ```ts
 * computeLaneSum(8, 1, (index) => index) // 5, elements 2 and 3
 * ```
 */
export function computeLaneSum(
	count: number,
	lane: number,
	product: (index: number) => number,
): number {
	return Array.from(
		{ length: count / 4 },
		(_, pair) => 8 * Math.floor(pair / 2) + 2 * lane + (pair % 2),
	).reduce((sum, index) => sum + product(index), 0)
}

/**
 * Sums a multiply's blocks as the kernel's four lanes do: each lane adds its term of each block in
 * single precision, then the lanes reduce as `(0 + 1) + (2 + 3)`.
 *
 * @param blocks - The blocks of the row
 * @param term - The single-precision term a block adds to a lane
 * @returns The sum, in single precision
 *
 * @example
 * ```ts
 * computeBlockSum(2, (block, lane) => lane) // 12
 * ```
 */
export function computeBlockSum(
	blocks: number,
	term: (block: number, lane: number) => number,
): number {
	const lanes = Array.from({ length: blocks }, (_, block) => block).reduce<readonly number[]>(
		(sums, block) => sums.map((sum, lane) => Math.fround(sum + term(block, lane))),
		[0, 0, 0, 0],
	)
	return Math.fround(
		Math.fround((lanes[0] ?? 0) + (lanes[1] ?? 0)) + Math.fround((lanes[2] ?? 0) + (lanes[3] ?? 0)),
	)
}

/**
 * Computes one output of the `multiplyQ8_0` export from a row of `Q8_0` blocks and a `Q8_0`
 * activation row, as the kernel computes it, bit for bit.
 *
 * @remarks
 * Each block's lanes hold exact integer dot products of its quants with the activation quants, and
 * each lane adds `fround(f32(lane) * fround(d * a))`, where `d` is the block's half-precision scale
 * and `a` the activation block's scale.
 *
 * @param view - The memory's bytes
 * @param weight - The byte address of the weight row
 * @param input - The byte address of the activation row
 * @param columns - The values of each row, a multiple of 32
 * @returns The output, in single precision
 *
 * @example
 * ```ts
 * computeQ8_0Dot(new DataView(memory.buffer), weight, input, 576)
 * ```
 */
export function computeQ8_0Dot(
	view: DataView,
	weight: number,
	input: number,
	columns: number,
): number {
	return computeBlockSum(columns / 32, (block, lane) => {
		const at = weight + 34 * block
		const scale = Math.fround(
			widenHalf(view.getUint16(at, true)) * view.getFloat32(input + columns + 4 * block, true),
		)
		const exact = computeLaneSum(
			32,
			lane,
			(index) => view.getInt8(at + 2 + index) * view.getInt8(input + 32 * block + index),
		)
		return Math.fround(Math.fround(exact) * scale)
	})
}

/**
 * Computes one output of the `multiplyQ5_0` export from a row of `Q5_0` blocks and a `Q8_0`
 * activation row, as the kernel computes it, bit for bit.
 *
 * @remarks
 * Element `j` of a block reads its nibble (`j` below 16: the low nibble of byte `j`; otherwise the
 * high nibble of byte `j - 16`) with bit `j` of the block's word as its fifth bit, minus 16, as
 * `dequantize_row_q5_0` does; the lanes then add as `computeQ8_0Dot` states.
 *
 * @example
 * ```ts
 * computeQ5_0Dot(new DataView(memory.buffer), weight, input, 576)
 * ```
 */
export function computeQ5_0Dot(
	view: DataView,
	weight: number,
	input: number,
	columns: number,
): number {
	return computeBlockSum(columns / 32, (block, lane) => {
		const at = weight + 22 * block
		const word = view.getUint32(at + 2, true)
		const scale = Math.fround(
			widenHalf(view.getUint16(at, true)) * view.getFloat32(input + columns + 4 * block, true),
		)
		const exact = computeLaneSum(32, lane, (index) => {
			const byte = view.getUint8(at + 6 + (index % 16))
			const nibble = index < 16 ? byte & 0x0f : byte >> 4
			const value = (nibble | (((word >>> index) & 1) << 4)) - 16
			return value * view.getInt8(input + 32 * block + index)
		})
		return Math.fround(Math.fround(exact) * scale)
	})
}

/**
 * Computes one output of the `multiplyQ4_K` export from a row of `Q4_K` blocks and a `Q8_K`
 * activation row, as the kernel computes it, bit for bit.
 *
 * @remarks
 * Run `r` of 32 elements takes the 6-bit scale and minimum `get_scale_min_k4(r)` reads. Each lane
 * holds the exact sum of `scale * nibble * quant` and of `minimum * sum` over its runs, and adds
 * `fround(fround(f32(p) * fround(d * a)) - fround(f32(m) * fround(dmin * a)))`.
 *
 * @example
 * ```ts
 * computeQ4_KDot(new DataView(memory.buffer), weight, input, 1536)
 * ```
 */
export function computeQ4_KDot(
	view: DataView,
	weight: number,
	input: number,
	columns: number,
): number {
	const blocks = columns / 256
	const bytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength)
	return computeBlockSum(blocks, (block, lane) => {
		const at = weight + 144 * block
		const factor = view.getFloat32(input + columns + 4 * block, true)
		const scale = Math.fround(widenHalf(view.getUint16(at, true)) * factor)
		const shift = Math.fround(widenHalf(view.getUint16(at + 2, true)) * factor)
		const pairs = Array.from({ length: 8 }, (_, run) => readScaleMin(bytes, at + 4, run))
		const exact = computeLaneSum(256, lane, (index) => {
			const run = Math.floor(index / 32)
			const byte = view.getUint8(at + 16 + 32 * Math.floor(index / 64) + (index % 32))
			const nibble = run % 2 === 0 ? byte & 0x0f : byte >> 4
			return (pairs[run]?.[0] ?? 0) * nibble * view.getInt8(input + 256 * block + index)
		})
		const minimums = [2 * lane, 2 * lane + 1].reduce(
			(sum, run) =>
				sum +
				(pairs[run]?.[1] ?? 0) *
					view.getInt16(input + columns + 4 * blocks + 16 * block + 2 * run, true),
			0,
		)
		return Math.fround(
			Math.fround(Math.fround(exact) * scale) - Math.fround(Math.fround(minimums) * shift),
		)
	})
}

/**
 * Computes one output of the `multiplyQ6_K` export from a row of `Q6_K` blocks and a `Q8_K`
 * activation row, as the kernel computes it, bit for bit.
 *
 * @remarks
 * Each 128 elements rebuild their 6-bit values from a nibble of `ql` and a bit pair of `qh`, minus
 * 32, as `dequantize_row_q6_K` does, and each 16 take their signed 8-bit scale. Each lane holds the
 * exact sum of `scale * value * quant`, and adds `fround(f32(p) * fround(d * a))`.
 *
 * @example
 * ```ts
 * computeQ6_KDot(new DataView(memory.buffer), weight, input, 1536)
 * ```
 */
export function computeQ6_KDot(
	view: DataView,
	weight: number,
	input: number,
	columns: number,
): number {
	return computeBlockSum(columns / 256, (block, lane) => {
		const at = weight + 210 * block
		const scale = Math.fround(
			widenHalf(view.getUint16(at + 208, true)) *
				view.getFloat32(input + columns + 4 * block, true),
		)
		const exact = computeLaneSum(256, lane, (index) => {
			const half = Math.floor(index / 128)
			const part = Math.floor((index % 128) / 32)
			const position = index % 32
			const byte = view.getUint8(at + 64 * half + 32 * (part % 2) + position)
			const nibble = part < 2 ? byte & 0x0f : byte >> 4
			const pair = (view.getUint8(at + 128 + 32 * half + position) >> (2 * part)) & 3
			const multiplier = view.getInt8(at + 192 + 8 * half + 2 * part + Math.floor(position / 16))
			return multiplier * ((nibble | (pair << 4)) - 32) * view.getInt8(input + 256 * block + index)
		})
		return Math.fround(Math.fround(exact) * scale)
	})
}

/**
 * Runs a TypeScript reference multiply over quantized blocks across a share of weight rows, writing
 * each output into the WebAssembly memory.
 *
 * @remarks
 * The kernel where the host refuses SIMD, for a block format's multiply export. It takes `dot`, the
 * format's reference (`computeQ8_0Dot`, `computeQ5_0Dot`, `computeQ4_KDot`, or `computeQ6_KDot`), the
 * format, then the export's arguments: the weight byte address, the quantized activation rows' byte
 * address, the output byte address, `rows`, `columns`, `count`, `stride`, and the share's
 * `[start, end)` rows. It writes `output[t * stride + r]` with the bits the export writes.
 *
 * @example
 * ```ts
 * multiplyBlockRows(memory, computeQ8_0Dot, 'Q8_0', ...buildMultiplyArguments(context, command), 0, command.rows)
 * ```
 */
export function multiplyBlockRows(
	memory: WebAssembly.Memory,
	dot: (view: DataView, weight: number, input: number, columns: number) => number,
	format: WeightFormat,
	weights: number,
	input: number,
	output: number,
	// The export's row count, which the share's bounds already carry.
	_rows: number,
	columns: number,
	count: number,
	stride: number,
	start: number,
	end: number,
): void {
	const bytes = new DataView(memory.buffer)
	const view = new Float32Array(memory.buffer)
	const { elements, bytes: size } = GGUF_BLOCKS[format]
	const pitch = (columns / elements) * size
	const span = computeActivationBytes(format, columns)
	const target = output / 4
	for (let token = 0; token < count; token += 1) {
		for (let row = start; row < end; row += 1) {
			view[target + token * stride + row] = dot(
				bytes,
				weights + row * pitch,
				input + token * span,
				columns,
			)
		}
	}
}

/**
 * Runs the TypeScript reference causal attention over a share of items, writing each output row
 * into the WebAssembly memory.
 *
 * @remarks
 * The exactness oracle of the WebAssembly `attend` export, and the kernel where the host refuses
 * SIMD. It takes the export's arguments: byte addresses of the query rows, the layer's key and value
 * rows, and the output rows, then `past`, `heads`, `ratio`, `head`, `projection`, `span`,
 * `dimension`, which is the width of one output row, and the share's `[start, end)` items, where an
 * item is `token * heads + index`. Each item's query head attends its key-value group `index / ratio`
 * at positions 0 to `past + token`, in double precision. The strict mode exponentiates through `exponentiate`, and the fast mode
 * through `Math.exp`.
 *
 * @param strict - If `true`, uses the arithmetic exponential; if `false`, `Math.exp`
 *
 * @example
 * ```ts
 * attendRows(memory, true, ...buildAttendArguments(context, command), 0, command.count * 9)
 * ```
 */
export function attendRows(
	memory: WebAssembly.Memory,
	strict: boolean,
	queries: number,
	keys: number,
	values: number,
	output: number,
	past: number,
	heads: number,
	ratio: number,
	head: number,
	projection: number,
	span: number,
	dimension: number,
	start: number,
	end: number,
): void {
	const view = new Float32Array(memory.buffer)
	const scale = 1 / Math.sqrt(head)
	for (let item = start; item < end; item += 1) {
		const token = Math.floor(item / heads)
		const index = item - token * heads
		const group = Math.floor(index / ratio)
		const query = queries / 4 + token * projection + index * head
		const key = keys / 4 + group * head
		const value = values / 4 + group * head
		const target = output / 4 + token * dimension + index * head
		const scores = new Float64Array(past + token + 1)
		for (let position = 0; position < scores.length; position += 1) {
			scores[position] = computeDot(view, query, key + position * span, head) * scale
		}
		const weights = computeMasses(scores, strict)
		const mass = weights.reduce((total, weight) => total + weight, 0)
		for (let lane = 0; lane < head; lane += 1) {
			const column = value + lane
			let sum = 0
			for (let position = 0; position < weights.length; position += 1) {
				sum += (weights[position] ?? 0) * (view[column + position * span] ?? 0)
			}
			view[target + lane] = sum / mass
		}
	}
}

/**
 * Runs the TypeScript reference SwiGLU gate over a share of items, writing each product into the
 * WebAssembly memory.
 *
 * @remarks
 * The exactness oracle of the WebAssembly `gate` export, and the kernel where the host refuses
 * SIMD. It takes the export's arguments: the byte addresses of the gate and up rows and of the
 * product rows, then `width` and the share's `[start, end)` items, where an item is `token * width
 * + lane`. Each item reads its gate value and its up value, `width` elements apart, in double
 * precision, and stores `gate / (1 + exp(-gate)) * up` in single precision. The strict mode
 * exponentiates through `exponentiate`, and the fast mode through `Math.exp`.
 *
 * @param strict - If `true`, uses the arithmetic exponential; if `false`, `Math.exp`
 *
 * @example
 * ```ts
 * gateRows(memory, true, ...buildGateArguments(context, command), 0, command.count * command.width)
 * ```
 */
export function gateRows(
	memory: WebAssembly.Memory,
	strict: boolean,
	input: number,
	output: number,
	width: number,
	start: number,
	end: number,
): void {
	const view = new Float32Array(memory.buffer)
	const source = input / 4
	const target = output / 4
	for (let item = start; item < end; item += 1) {
		const row = source + item + Math.floor(item / width) * width
		const gate = view[row] ?? 0
		const exponential = strict ? exponentiate(-gate) : Math.exp(-gate)
		view[target + item] = (gate / (1 + exponential)) * (view[row + width] ?? 0)
	}
}

/**
 * Runs the TypeScript reference causal convolution over a share of a delta block's channels, in
 * place in the WebAssembly memory.
 *
 * @remarks
 * The kernel a `convolve` command runs. It takes `buildConvolveArguments`' values: the byte addresses
 * of the fused projection rows, of the block's window, and of its taps, then `count`, the number of
 * `channels`, the row `stride` in elements, and the share's `[start, end)` channels. Each channel
 * carries its three earlier inputs from the window's rows, the oldest first; at each row it sums its
 * `CONVOLUTION_TAPS` taps times those inputs and its own, the oldest under the first tap, in double
 * precision, and stores the sum's SiLU, `sum / (1 + exp(-sum))`, in single precision over its input.
 * The window then holds the channel's last three inputs. The strict mode exponentiates through
 * `exponentiate`, and the fast mode through `Math.exp`.
 *
 * @param strict - If `true`, uses the arithmetic exponential; if `false`, `Math.exp`
 *
 * @example
 * ```ts
 * convolveRows(memory, true, ...buildConvolveArguments(context, command), 0, 6144)
 * ```
 */
export function convolveRows(
	memory: WebAssembly.Memory,
	strict: boolean,
	rows: number,
	window: number,
	taps: number,
	count: number,
	channels: number,
	stride: number,
	start: number,
	end: number,
): void {
	const view = new Float32Array(memory.buffer)
	const source = rows / 4
	const cache = window / 4
	for (let channel = start; channel < end; channel += 1) {
		const weights = taps / 4 + channel * CONVOLUTION_TAPS
		const oldest = view[weights] ?? 0
		const older = view[weights + 1] ?? 0
		const old = view[weights + 2] ?? 0
		const own = view[weights + 3] ?? 0
		let first = view[cache + channel] ?? 0
		let second = view[cache + channels + channel] ?? 0
		let third = view[cache + 2 * channels + channel] ?? 0
		for (let token = 0; token < count; token += 1) {
			const at = source + token * stride + channel
			const input = view[at] ?? 0
			const sum = oldest * first + older * second + old * third + own * input
			view[at] = sum / (1 + (strict ? exponentiate(-sum) : Math.exp(-sum)))
			first = second
			second = third
			third = input
		}
		view[cache + channel] = first
		view[cache + channels + channel] = second
		view[cache + 2 * channels + channel] = third
	}
}

/**
 * Runs the TypeScript reference gated delta rule over a share of a delta block's value heads, in the
 * WebAssembly memory.
 *
 * @remarks
 * The kernel a `recur` command runs. It takes `buildRecurArguments`' values: the byte addresses of
 * the fused projection rows, of the block's matrices, and of the output rows, then `count`, the
 * `keys`, the `values`, the `head` width, the projection row `stride`, and the output row `spacing`,
 * in elements, and the share's `[start, end)` value heads. A projection row holds the unit query
 * heads, the unit key heads, the value heads, the gate, and then each value head's beta and its
 * decay factor. For each value head `j`, reading key head `j % keys`, and each row in order, it runs
 * every matrix row in two passes: the first multiplies each element by the decay and takes the
 * row's dot product with the key, and the second adds `(value - dot) * beta` times the key and takes
 * the dot product with the query, which it writes scaled by `1 / √head`. Every product and sum is
 * rounded to single precision, with no fused multiply-add, and a dot product sums column `k` into
 * lane `k % 4`, in ascending order, and reduces the lanes as `(0 + 1) + (2 + 3)`.
 *
 * @example
 * ```ts
 * recurRows(memory, ...buildRecurArguments(context, command), 0, 16)
 * ```
 */
export function recurRows(
	memory: WebAssembly.Memory,
	rows: number,
	matrix: number,
	output: number,
	count: number,
	keys: number,
	values: number,
	head: number,
	stride: number,
	spacing: number,
	start: number,
	end: number,
): void {
	const view = new Float32Array(memory.buffer)
	const scale = Math.fround(1 / Math.sqrt(head))
	const channels = (2 * keys + values) * head
	for (let index = start; index < end; index += 1) {
		const lane = (index % keys) * head
		const cells = matrix / 4 + index * head * head
		for (let token = 0; token < count; token += 1) {
			const row = rows / 4 + token * stride
			const query = row + lane
			const key = row + keys * head + lane
			const value = row + 2 * keys * head + index * head
			const beta = view[row + channels + values * head + index] ?? 0
			const decay = view[row + channels + values * head + values + index] ?? 0
			const target = output / 4 + token * spacing + index * head
			for (let line = 0; line < head; line += 1) {
				const cell = cells + line * head
				const predicted = decayLine(view, cell, key, head, decay)
				const change = Math.fround(Math.fround((view[value + line] ?? 0) - predicted) * beta)
				view[target + line] = Math.fround(correctLine(view, cell, key, query, head, change) * scale)
			}
		}
	}
}

/**
 * Multiplies one matrix row of the delta rule by its decay factor in place and returns the row's dot
 * product with a key, every product and sum rounded to single precision over four lanes.
 *
 * @remarks
 * The first pass `recurRows` runs over a row; `width` is a multiple of 4.
 *
 * @param view - The memory's 32-bit floats
 * @param row - The element offset of the matrix row
 * @param key - The element offset of the key head
 * @param width - The row's width
 * @param decay - The decay factor
 * @returns The dot product, in single precision
 *
 * @example
 * ```ts
 * decayLine(view, cell, key, 128, 0.97)
 * ```
 */
export function decayLine(
	view: Float32Array,
	row: number,
	key: number,
	width: number,
	decay: number,
): number {
	let one = 0
	let two = 0
	let three = 0
	let four = 0
	for (let column = 0; column < width; column += 4) {
		const at = row + column
		const first = Math.fround((view[at] ?? 0) * decay)
		const second = Math.fround((view[at + 1] ?? 0) * decay)
		const third = Math.fround((view[at + 2] ?? 0) * decay)
		const fourth = Math.fround((view[at + 3] ?? 0) * decay)
		view[at] = first
		view[at + 1] = second
		view[at + 2] = third
		view[at + 3] = fourth
		one = Math.fround(one + Math.fround(first * (view[key + column] ?? 0)))
		two = Math.fround(two + Math.fround(second * (view[key + column + 1] ?? 0)))
		three = Math.fround(three + Math.fround(third * (view[key + column + 2] ?? 0)))
		four = Math.fround(four + Math.fround(fourth * (view[key + column + 3] ?? 0)))
	}
	return Math.fround(Math.fround(one + two) + Math.fround(three + four))
}

/**
 * Adds a correction times a key to one matrix row of the delta rule in place and returns the row's
 * dot product with a query, every product and sum rounded to single precision over four lanes.
 *
 * @remarks
 * The second pass `recurRows` runs over a row; `width` is a multiple of 4.
 *
 * @param view - The memory's 32-bit floats
 * @param row - The element offset of the matrix row
 * @param key - The element offset of the key head
 * @param query - The element offset of the query head
 * @param width - The row's width
 * @param change - The correction, `(value - dot) * beta`
 * @returns The dot product, in single precision
 *
 * @example
 * ```ts
 * correctLine(view, cell, key, query, 128, 0.25)
 * ```
 */
export function correctLine(
	view: Float32Array,
	row: number,
	key: number,
	query: number,
	width: number,
	change: number,
): number {
	let one = 0
	let two = 0
	let three = 0
	let four = 0
	for (let column = 0; column < width; column += 4) {
		const at = row + column
		const first = Math.fround((view[at] ?? 0) + Math.fround(change * (view[key + column] ?? 0)))
		const second = Math.fround(
			(view[at + 1] ?? 0) + Math.fround(change * (view[key + column + 1] ?? 0)),
		)
		const third = Math.fround(
			(view[at + 2] ?? 0) + Math.fround(change * (view[key + column + 2] ?? 0)),
		)
		const fourth = Math.fround(
			(view[at + 3] ?? 0) + Math.fround(change * (view[key + column + 3] ?? 0)),
		)
		view[at] = first
		view[at + 1] = second
		view[at + 2] = third
		view[at + 3] = fourth
		one = Math.fround(one + Math.fround(first * (view[query + column] ?? 0)))
		two = Math.fround(two + Math.fround(second * (view[query + column + 1] ?? 0)))
		three = Math.fround(three + Math.fround(third * (view[query + column + 2] ?? 0)))
		four = Math.fround(four + Math.fround(fourth * (view[query + column + 3] ?? 0)))
	}
	return Math.fround(Math.fround(one + two) + Math.fround(three + four))
}

/**
 * Computes the RMS normalization's scale of one row, `1 / √(mean(x²) + epsilon)`, summing the squares
 * in double precision in index order.
 *
 * @param view - The memory's 32-bit floats
 * @param offset - The element offset of the row
 * @param width - The row's width
 * @param epsilon - The normalization's epsilon
 * @returns The scale
 *
 * @example
 * ```ts
 * computeRowScale(new Float32Array([3, 4]), 0, 2, 0) // 1 / √12.5
 * ```
 */
export function computeRowScale(
	view: Float32Array,
	offset: number,
	width: number,
	epsilon: number,
): number {
	let squares = 0
	for (let index = 0; index < width; index += 1) {
		const value = view[offset + index] ?? 0
		squares += value * value
	}
	return 1 / Math.sqrt(squares / width + epsilon)
}

/**
 * Writes rows RMS-normalized and multiplied by one gain, each element `gain * x * scale` in double
 * precision, stored in single precision.
 *
 * @remarks
 * The rows sit end to end, `width` elements each, and every row reads the same `width` gains. The
 * target can be the source, since each element is read before it is written.
 *
 * @param view - The memory's 32-bit floats
 * @param gain - The element offset of the gains
 * @param source - The element offset of the first row read
 * @param target - The element offset of the first row written
 * @param rows - The number of rows
 * @param width - The width of one row
 * @param epsilon - The normalization's epsilon
 *
 * @example
 * ```ts
 * writeNormedRows(view, gain, residual, normed, count, 576, 1e-5)
 * ```
 */
export function writeNormedRows(
	view: Float32Array,
	gain: number,
	source: number,
	target: number,
	rows: number,
	width: number,
	epsilon: number,
): void {
	for (let row = 0; row < rows; row += 1) {
		const scale = computeRowScale(view, source + row * width, width, epsilon)
		for (let lane = 0; lane < width; lane += 1) {
			view[target + row * width + lane] =
				(view[gain + lane] ?? 0) * (view[source + row * width + lane] ?? 0) * scale
		}
	}
}

/**
 * Scales rows to unit length in place, each element `x / √(Σx² + epsilon)` in double precision,
 * stored in single precision.
 *
 * @remarks
 * It equals llama.cpp's RMS normalization at `epsilon / width` followed by `1 / √width`, as the gated
 * delta rule normalizes its queries and keys.
 *
 * @param view - The memory's 32-bit floats
 * @param offset - The element offset of the first row
 * @param rows - The number of rows, end to end
 * @param width - The width of one row
 * @param epsilon - The normalization's epsilon
 *
 * @example
 * ```ts
 * writeUnitRows(view, row, 32, 128, 1e-6)
 * ```
 */
export function writeUnitRows(
	view: Float32Array,
	offset: number,
	rows: number,
	width: number,
	epsilon: number,
): void {
	for (let row = 0; row < rows; row += 1) {
		const start = offset + row * width
		let squares = 0
		for (let lane = 0; lane < width; lane += 1) {
			const value = view[start + lane] ?? 0
			squares += value * value
		}
		const scale = 1 / Math.sqrt(squares + epsilon)
		for (let lane = 0; lane < width; lane += 1)
			view[start + lane] = (view[start + lane] ?? 0) * scale
	}
}

/**
 * Computes the logistic sigmoid of a number, `1 / (1 + e^-x)`, in double precision.
 *
 * @param value - The number
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The sigmoid
 *
 * @example
 * ```ts
 * computeSigmoid(0, true) // 0.5
 * ```
 */
export function computeSigmoid(value: number, strict: boolean): number {
	return 1 / (1 + (strict ? exponentiate(-value) : Math.exp(-value)))
}

/**
 * Computes the softplus of a number, `log(1 + e^x)`, or the number itself above 20, in double
 * precision.
 *
 * @remarks
 * The logarithm is the host's `Math.log1p`, in both modes, as the rotary table reads the host's
 * `Math.cos` and `Math.sin`.
 *
 * @param value - The number
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The softplus
 *
 * @example
 * ```ts
 * computeSoftplus(21, true) // 21
 * ```
 */
export function computeSoftplus(value: number, strict: boolean): number {
	return value > 20 ? value : Math.log1p(strict ? exponentiate(value) : Math.exp(value))
}

/**
 * Computes a delta block's decay factor for one value head, `exp(softplus(alpha + bias) * factor)`,
 * in double precision.
 *
 * @remarks
 * `factor` mirrors `ssm_a`, which a Qwen3.5 file stores as `-exp(A_log)`, so the factor is below 1.
 *
 * @param alpha - The value head's alpha projection
 * @param bias - The value head's bias, mirroring `ssm_dt.bias`
 * @param factor - The value head's factor, mirroring `ssm_a`
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The decay factor
 *
 * @example
 * ```ts
 * computeDecay(0, 0, 0, true) // 1
 * ```
 */
export function computeDecay(alpha: number, bias: number, factor: number, strict: boolean): number {
	const exponent = computeSoftplus(alpha + bias, strict) * factor
	return strict ? exponentiate(exponent) : Math.exp(exponent)
}

/**
 * Builds the multiply commands of a fused matrix's runs: one per run, each writing its rows' columns
 * of the `stride`-wide output rows, in run order.
 *
 * @param runs - The matrix's runs
 * @param columns - The width of the input rows
 * @param input - The element offset, from the activations, of the input rows
 * @param output - The element offset, from the activations, of the output rows
 * @param stride - The number of elements from one output row to the next
 * @param count - The number of rows
 * @returns The commands
 *
 * @example
 * ```ts
 * for (const command of buildRunCommands(block.gate, 576, normed, gated, 3072, 4)) executor.multiply(command)
 * ```
 */
export function buildRunCommands(
	runs: readonly MatrixLayout[],
	columns: number,
	input: number,
	output: number,
	stride: number,
	count: number,
): readonly MultiplyCommand[] {
	return runs.map((run, index) => ({
		weight: run.offset,
		format: run.format,
		rows: run.rows,
		columns,
		input,
		output: output + runs.slice(0, index).reduce((rows, prior) => rows + prior.rows, 0),
		stride,
		count,
	}))
}

/**
 * Computes the width of one row of an attention block's fused query, key, and value projection.
 *
 * @remarks
 * Where the family's `gated` is `true`, the query rows hold a gate as wide as each head beside it.
 *
 * @example
 * ```ts
 * computeProjection({ ...architecture, family: 'llama', queries: 9, groups: 3, head: 64 }) // 960
 * ```
 */
export function computeProjection(architecture: Architecture): number {
	const { family, queries, groups, head } = architecture
	return (ARCHITECTURE_FAMILIES[family].gated ? 2 : 1) * queries * head + 2 * groups * head
}

/**
 * Computes the number of channels a delta block's convolution reads: one for each element of its
 * query, key, and value heads.
 *
 * @example
 * ```ts
 * computeChannels({ interval: 4, keys: 16, values: 16, head: 128, taps: 4 }) // 6144
 * ```
 */
export function computeChannels(delta: DeltaBlock): number {
	return (2 * delta.keys + delta.values) * delta.head
}

/**
 * Computes the width of one row of a delta block's fused projection: its channels, its gate, its
 * betas, and its alphas.
 *
 * @example
 * ```ts
 * computeDeltaProjection({ interval: 4, keys: 16, values: 16, head: 128, taps: 4 }) // 8224
 * ```
 */
export function computeDeltaProjection(delta: DeltaBlock): number {
	return computeChannels(delta) + delta.values * delta.head + 2 * delta.values
}

/**
 * Computes the width of one row of the `projected` activations: the widest fused projection row a
 * block of the decoder writes.
 *
 * @example
 * ```ts
 * computeProjectedWidth(architecture) // 8224, for Qwen3.5-0.8B's shape
 * ```
 */
export function computeProjectedWidth(architecture: Architecture): number {
	const { delta } = architecture
	return Math.max(
		computeProjection(architecture),
		delta === undefined ? 0 : computeDeltaProjection(delta),
	)
}

/**
 * Computes the number of delta blocks among a decoder's first blocks, without listing them.
 *
 * @remarks
 * Equals the count of `delta` in the same number of leading `computeMixers` members, so a shape whose
 * layer count is malformed costs nothing to size.
 *
 * @param architecture - The decoder's shape
 * @param depth - The number of leading blocks
 * @returns The count
 *
 * @example
 * ```ts
 * computeDeltaCount(architecture, 24) // 18, at an interval of 4
 * ```
 */
export function computeDeltaCount(architecture: Architecture, depth: number): number {
	const { delta } = architecture
	return delta === undefined ? 0 : depth - Math.floor(depth / delta.interval)
}

/**
 * Computes the number of weight elements a tied decoder holds, however a forward arranges them.
 *
 * @remarks
 * The embedding holds `vocabulary * dimension`. Each block holds two norm gains, its fused
 * projection, its output projection, and the gate, up, and down matrices of its feed-forward block.
 * An attention block adds its query and key gains where the family's `normed` is `true`, and a delta
 * block its taps, its bias, its decay, and its gated gain. The final norm holds one gain.
 *
 * @example
 * ```ts
 * computeWeightLength(smollm) // 134515008, for SmolLM2-135M's shape
 * ```
 */
export function computeWeightLength(architecture: Architecture): number {
	const { family, dimension, layers, queries, head, width, vocabulary, delta } = architecture
	const deltas = computeDeltaCount(architecture, layers)
	const shared = 2 * dimension + 3 * width * dimension
	const attention =
		computeProjection(architecture) * dimension +
		queries * head * dimension +
		(ARCHITECTURE_FAMILIES[family].normed ? 2 * head : 0)
	const mixed =
		delta === undefined
			? 0
			: computeDeltaProjection(delta) * dimension +
				delta.values * delta.head * dimension +
				delta.taps * computeChannels(delta) +
				2 * delta.values +
				delta.head
	return (
		vocabulary * dimension +
		layers * shared +
		(layers - deltas) * attention +
		deltas * mixed +
		dimension
	)
}

/**
 * Computes the element offset of the blocks' caches in the kernel memory.
 *
 * @remarks
 * The kernel memory holds four regions, each aligned to `MEMORY_ALIGNMENT` elements, in the order
 * `MemoryLayout` names: the cache from element 0; then the activations, which
 * `MultiplyCommand.input` and `MultiplyCommand.output` offset; then the quantized activations; then
 * the weights, which `MultiplyCommand.weight` locates by byte. The cache holds each block's cache in
 * layer order, as `computeBlockOffset` places them. The cache opens
 * the memory at every shape, so the offset is 0; the architecture parameter keeps the signature the
 * offsets of the other regions share.
 *
 * @example
 * ```ts
 * computeCacheOffset(architecture) // 0
 * ```
 */
export function computeCacheOffset(_architecture: Architecture): number {
	return 0
}

/**
 * Computes the element offset of one block's cache in the kernel memory, without listing any block.
 *
 * @remarks
 * An attention block's cache holds `limit` key rows, then `limit` value rows, each `groups * head`
 * elements wide. A delta block's holds the `taps - 1` earlier rows its convolution reads, each as
 * wide as its channels, then its value heads' matrices, `head * head` elements each, whatever the
 * limit. The offset at `layers` is where the caches end.
 *
 * @param architecture - The decoder's shape
 * @param limit - The most state tokens one forward admits
 * @param layer - The block, from 0 to `layers`
 * @returns The element offset
 *
 * @example
 * ```ts
 * computeBlockOffset(smollm, 128, 1) // 49152, for SmolLM2-135M's shape
 * ```
 */
export function computeBlockOffset(
	architecture: Architecture,
	limit: number,
	layer: number,
): number {
	const { groups, head, delta } = architecture
	const deltas = computeDeltaCount(architecture, layer)
	const state =
		delta === undefined
			? 0
			: (delta.taps - 1) * computeChannels(delta) + delta.values * delta.head * delta.head
	return (
		computeCacheOffset(architecture) + (layer - deltas) * 2 * limit * groups * head + deltas * state
	)
}

/**
 * Computes the element offset of the activations in the kernel memory.
 *
 * @remarks
 * The activations follow the cache, so the offset derives from the architecture and the limit
 * alone. The executor's `attend` reads the fused projection rows from
 * activation element 0, `computeProjection` elements each, and writes its output rows
 * from activation element `limit * computeProjectedWidth`, `limit` rows of `queries * head` elements.
 * A forward places its other activation rows after those, and sizes the memory to hold them.
 *
 * @example
 * ```ts
 * computeActivationOffset(smollm, 128) // 1474560, for SmolLM2-135M's shape
 * ```
 */
export function computeActivationOffset(architecture: Architecture, limit: number): number {
	return alignOffset(computeBlockOffset(architecture, limit, architecture.layers), MEMORY_ALIGNMENT)
}

/**
 * Computes where one thread's share of a range starts, in whole bands, so that each thread holds an
 * equal number of bands give or take one.
 *
 * @remarks
 * Thread `index` holds `[computeShare(total, index, size, band), computeShare(total, index + 1,
 * size, band))`. The share of `index === size` is `total`, so the shares cover the range exactly. A
 * share may be empty when the range holds fewer bands than there are threads.
 *
 * @param total - The length of the range
 * @param index - The thread, from 0 to `size`
 * @param size - The number of threads
 * @param band - The unit each share holds a whole number of, except the range's last
 *
 * @example
 * ```ts
 * [0, 1, 2, 3, 4].map((index) => computeShare(10, index, 4, 2)) // [0, 2, 4, 6, 10]
 * ```
 */
export function computeShare(total: number, index: number, size: number, band: number): number {
	return Math.min(total, band * Math.floor((index * Math.ceil(total / band)) / size))
}

/**
 * Checks whether a value is a safe integer at least as large as a floor.
 *
 * @example
 * ```ts
 * matchesCount(3, 1) // true
 * matchesCount(1.5, 1) // false
 * ```
 */
export function matchesCount(value: number, floor: number): boolean {
	return Number.isSafeInteger(value) && value >= floor
}

/**
 * Refuses a count that is not a positive integer, with the `ARGUMENT` code.
 *
 * @remarks
 * The message names the entity that needs the count and the count's name, and the error's `context`
 * holds the value under that name.
 *
 * @param value - The count
 * @param subject - The entity that needs the count, such as `A backbone`
 * @param name - The count's name, such as `limit`
 *
 * @example
 * ```ts
 * checkCount(0, 'A backbone', 'limit') // throws InferError { code: 'ARGUMENT', context: { limit: 0 } }
 * ```
 */
export function checkCount(value: number, subject: string, name: string): void {
	if (matchesCount(value, 1)) return
	throw new InferError(`${subject} needs a positive integer ${name}; ${value} is not one.`, {
		code: 'ARGUMENT',
		context: { [name]: value },
	})
}

/**
 * Refuses an executor context the kernels cannot run, with the `ARGUMENT` code.
 *
 * @remarks
 * The architecture's counts, its delta blocks' counts, and the limit must be positive integers, the
 * key-value heads must divide the query heads, and an even rotary width must fit the head. A `llama`
 * shape's query heads must span the dimension and rotate whole, and it has no delta blocks. A delta
 * block's key heads must divide its value heads, and its value heads must fit the feed-forward width,
 * whose gate rows hold them; its convolution must read `CONVOLUTION_TAPS` taps, and its head width
 * must be a multiple of 4, the lanes its dot products sum in. With a compiled module, the attention
 * head width must be a multiple of 4. The
 * memory must hold the weights, the cache, and the activation rows the executor's `attend` reads and
 * writes. A vision encoder's context, which carries a `projector`, refuses as `checkVisionContext`
 * states instead.
 *
 * @example
 * ```ts
 * checkContext({ ...context, limit: 0 }) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkContext(context: ExecutorContext | VisionContext): void {
	if ('projector' in context) {
		checkVisionContext(context)
		return
	}
	const { architecture, limit, memory, module } = context
	const { family, dimension, layers, queries, groups, head, rotary, width, vocabulary, delta } =
		architecture
	const counts = {
		dimension,
		layers,
		queries,
		groups,
		head,
		rotary,
		width,
		vocabulary,
		limit,
		...(delta === undefined
			? {}
			: {
					'delta.interval': delta.interval,
					'delta.keys': delta.keys,
					'delta.values': delta.values,
					'delta.head': delta.head,
					'delta.taps': delta.taps,
				}),
	}
	const invalid = Object.entries(counts).filter(([, count]) => !matchesCount(count, 1))
	if (invalid.length > 0) {
		throw new InferError(
			`The executor context needs positive integers; ${invalid.map(([key]) => key).join(', ')} is not one.`,
			{ code: 'ARGUMENT', context: counts },
		)
	}
	if (family === 'llama' && (queries * head !== dimension || delta !== undefined)) {
		throw new InferError(
			`A llama architecture needs its ${queries} query heads of ${head} to span its dimension of ${dimension}, and no delta blocks.`,
			{ code: 'ARGUMENT', context: { dimension, queries, head, delta } },
		)
	}
	if (queries % groups !== 0) {
		throw new InferError(
			`The architecture needs its ${groups} key-value heads to divide its ${queries} query heads.`,
			{ code: 'ARGUMENT', context: { queries, groups } },
		)
	}
	if (rotary % 2 !== 0 || rotary > head || (family === 'llama' && rotary !== head)) {
		throw new InferError(
			`The architecture needs an even rotary width no wider than its head of ${head}, and a llama one exactly as wide; ${rotary} is not one.`,
			{ code: 'ARGUMENT', context: { head, rotary } },
		)
	}
	if (
		delta !== undefined &&
		(delta.values % delta.keys !== 0 || delta.values * delta.head > width)
	) {
		throw new InferError(
			`The delta blocks need their ${delta.keys} key heads to divide their ${delta.values} value heads, and value heads of ${delta.head} that fit the feed-forward width of ${width}.`,
			{ code: 'ARGUMENT', context: { delta, width } },
		)
	}
	if (delta !== undefined && (delta.taps !== CONVOLUTION_TAPS || delta.head % 4 !== 0)) {
		throw new InferError(
			`The delta blocks need a convolution of ${CONVOLUTION_TAPS} taps and heads whose width is a multiple of 4; ${delta.taps} taps of heads of ${delta.head} is not one.`,
			{ code: 'ARGUMENT', context: { taps: delta.taps, head: delta.head } },
		)
	}
	if (module !== undefined && head % 4 !== 0) {
		throw new InferError(
			`The SIMD kernel steps four lanes at a time; a head width of ${head} is not a multiple of 4.`,
			{ code: 'ARGUMENT', context: { head } },
		)
	}
	const offset = context.offset ?? 0
	if (!matchesCount(offset, 0) || offset % MEMORY_ALIGNMENT !== 0) {
		throw new InferError(
			`A context workspace offset must be a non-negative integer multiple of ${MEMORY_ALIGNMENT}; it received ${offset}.`,
			{ code: 'ARGUMENT', context: { offset } },
		)
	}
	const needed =
		(offset +
			computeActivationOffset(architecture, limit) +
			limit * (computeProjectedWidth(architecture) + queries * head)) *
		4
	if (memory.buffer.byteLength < needed) {
		throw new InferError(
			`The memory holds ${memory.buffer.byteLength} bytes; the weights, the cache, and the attention rows need at least ${needed}.`,
			{ code: 'ARGUMENT', context: { bytes: memory.buffer.byteLength, needed } },
		)
	}
}

/**
 * Refuses backbone options that a backbone cannot run over, with the `ARGUMENT` code, naming every
 * fault in one refusal.
 *
 * @remarks
 * It refuses first as `checkContext` states, for a context no executor starts on. Then it reads
 * these faults from the options alone: a `digest` that is not 64 lowercase hexadecimal characters, a
 * `tied` that is not a boolean, a memory that holds fewer than the 4 bytes per element
 * `computeMemoryLength` gives for the context's `architecture` and `limit`, and an executor whose
 * `shared` is `true` over a memory that is not shared. The error's `context` holds `digest` and
 * `tied`, each the faulty value; `bytes` and `needed`, the memory's length and the layout's, when
 * the memory is short; and `shared`, the executor's, when it needs a shared memory. It reads no fact
 * the options do not carry, such as which context the executor started on.
 *
 * @param options - The backbone's options
 *
 * @example
 * ```ts
 * checkBackboneOptions({ ...options, digest: 'abc' }) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkBackboneOptions(options: BackboneOptions): void {
	const { context, executor, digest, tied } = options
	checkContext(context)
	const { architecture, limit, memory } = context
	const bytes = memory.buffer.byteLength
	const needed = 4 * ((context.offset ?? 0) + computeMemoryLength(architecture, limit))
	checkFaults(
		[
			[
				{ digest },
				isString(digest) && SHA256_PATTERN.test(digest),
				`digest is ${isString(digest) ? quoteFaultText(digest) : `of type ${typeof digest}`}, not 64 lowercase hexadecimal characters`,
			],
			[{ tied }, isBoolean(tied), `tied is of type ${typeof tied}, not a boolean`],
			[
				{ bytes, needed },
				bytes >= needed,
				`the memory holds ${bytes} bytes, fewer than the ${needed} its architecture lays out at a limit of ${limit}`,
			],
			[
				{ shared: executor.shared },
				!executor.shared || isSharedArrayBuffer(memory.buffer),
				'the executor needs a shared memory, and the memory is not shared',
			],
		],
		(named) => `A backbone refuses its options: ${named}.`,
	)
}

/**
 * Refuses a share that is not a range of whole units within `[0, total]`, with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * checkShare(2, 1, 4) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkShare(start: number, end: number, total: number): void {
	if (!matchesCount(start, 0) || !matchesCount(end, start) || end > total) {
		throw new InferError(
			`A share runs from ${start} to ${end}; it needs whole bounds with 0 <= start <= end <= ${total}.`,
			{ code: 'ARGUMENT', context: { start, end, total } },
		)
	}
}

/**
 * Refuses work whose signal has already aborted, with the `ABORT` code and the signal's reason as
 * its cause.
 *
 * @param signal - The caller's signal, or undefined when the call cannot be cancelled
 * @param subject - What the signal cancelled, named in the message
 *
 * @example
 * ```ts
 * checkSignal(AbortSignal.abort(), 'The start') // throws a InferError with the ABORT code
 * ```
 */
export function checkSignal(signal: AbortSignal | undefined, subject: string): void {
	if (signal?.aborted === true) {
		throw new InferError(`${subject} was aborted.`, { code: 'ABORT', cause: signal.reason })
	}
}

/**
 * Refuses a call on an entity that has been destroyed, with the `DESTROYED` code.
 *
 * @param destroyed - If `true`, the entity has been destroyed and the call throws; if `false`, it
 * returns
 * @param subject - The entity, named in the message
 *
 * @example
 * ```ts
 * checkDestroyed(true, 'The executor') // throws a InferError with the DESTROYED code
 * ```
 */
export function checkDestroyed(destroyed: boolean, subject: string): void {
	if (destroyed) throw new InferError(`${subject} has been destroyed.`, { code: 'DESTROYED' })
}

/**
 * Refuses to start an entity that has been destroyed, with the `DESTROYED` code, or that has already
 * started, with the `ARGUMENT` code.
 *
 * @param destroyed - If `true`, the entity has been destroyed and the call throws as
 * `checkDestroyed` states; if `false`, the started check follows
 * @param started - If `true`, the entity has started and the call throws; if `false`, it returns
 * @param subject - The entity, named in the message
 *
 * @example
 * ```ts
 * checkStart(false, true, 'The thread host') // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkStart(destroyed: boolean, started: boolean, subject: string): void {
	checkDestroyed(destroyed, subject)
	if (started) {
		throw new InferError(`${subject} has already started; destroy it and create another.`, {
			code: 'ARGUMENT',
		})
	}
}

/**
 * Returns an executor's bound kernel, refusing an executor that has been destroyed with the
 * `DESTROYED` code and one that has not started with the `ARGUMENT` code.
 *
 * @param kernel - The kernel the executor's start bound, or undefined before its start
 * @param destroyed - If `true`, the executor has been destroyed and the call throws; if `false`, the
 * started check follows
 * @returns The kernel
 *
 * @example
 * ```ts
 * requireKernel(undefined, false) // throws a InferError with the ARGUMENT code
 * ```
 */
export function requireKernel<T>(kernel: T | undefined, destroyed: boolean): T {
	checkDestroyed(destroyed, 'The executor')
	if (kernel === undefined) {
		throw new InferError('The executor has not started; call start with a context first.', {
			code: 'ARGUMENT',
		})
	}
	return kernel
}

/**
 * Builds the `multiply` export's arguments for a command, every one but the share, refusing a
 * command the memory cannot hold with the `ARGUMENT` code.
 *
 * @remarks
 * It returns the weight byte address, the byte address of the rows the multiply reads, and the
 * output byte address, then `rows`, `columns`, `count`, and `stride`. The input and output offsets
 * count elements from the activations. The rows the multiply reads are the input rows for an `F32`
 * command, and the quantized region of `computeMemoryLayout` for a command whose
 * `ACTIVATION_FORMATS` format quantizes, where `buildQuantizeArguments` puts them. `columns` must be
 * a whole number of the format's blocks, and, for `F32` and `BF16` with a compiled module, a
 * multiple of 4. The weight matrix must end within the memory's bytes, the input rows and each of
 * the `count` output rows, `stride` elements apart, within the memory, and the quantized rows within
 * their region. Every offset is a non-negative number below 2^32, so a byte address at or above 2^31 compares unsigned here, and the
 * kernel reads it unsigned. A vision context's regions are those `computeVisionLayout` places, and
 * a decoder context's those `computeMemoryLayout` places.
 *
 * @example
 * ```ts
 * buildMultiplyArguments(context, { weight: 0, format: 'F32', rows: 2, columns: 4, input: 0, output: 4, stride: 2, count: 1 })
 * ```
 */
export function buildMultiplyArguments(
	context: ExecutorContext | VisionContext,
	command: MultiplyCommand,
): readonly [number, number, number, number, number, number, number] {
	const { weight, format, rows, columns, input, output, stride, count } = command
	const { limit, memory, module } = context
	if (
		![rows, columns, count].every((size) => matchesCount(size, 1)) ||
		![weight, input, output].every((offset) => matchesCount(offset, 0)) ||
		!matchesCount(stride, rows)
	) {
		throw new InferError(
			'A multiply needs positive integer rows, columns, and count, non-negative integer offsets, and an integer stride of at least its rows.',
			{ code: 'ARGUMENT', context: { weight, rows, columns, input, output, stride, count } },
		)
	}
	if (!Object.hasOwn(ACTIVATION_FORMATS, format)) {
		throw new InferError(
			`A multiply reads F32, BF16, Q5_0, Q8_0, Q4_K, or Q6_K weights; ${quoteFaultText(String(format))} is not one.`,
			{ code: 'ARGUMENT', context: { format: String(format) } },
		)
	}
	const { elements, bytes } = GGUF_BLOCKS[format]
	if ((format === 'F32' || format === 'BF16') && module !== undefined && columns % 4 !== 0) {
		throw new InferError(
			`The SIMD kernel reduces four columns at a time; ${columns} columns is not a multiple of 4.`,
			{ code: 'ARGUMENT', context: { columns } },
		)
	}
	if (columns % elements !== 0) {
		throw new InferError(
			`A ${format} row holds whole blocks of ${elements} values; ${columns} columns is not a multiple of ${elements}.`,
			{ code: 'ARGUMENT', context: { format, columns } },
		)
	}
	const layout =
		'projector' in context
			? computeVisionLayout(context.projector, limit)
			: computeMemoryLayout(context.architecture, limit, context.offset)
	const length = memory.buffer.byteLength
	const quantized = ACTIVATION_FORMATS[format] !== 'F32'
	const reading = quantized ? count * computeActivationBytes(format, columns) : 0
	if (
		weight + (rows * columns * bytes) / elements > length ||
		4 * (layout.activations + input + count * columns) > length ||
		4 * (layout.activations + output + (count - 1) * stride + rows) > length ||
		layout.quantized + reading > layout.weights
	) {
		throw new InferError(
			'A multiply reaches past its region: the weight matrix must end within the memory, the input and output rows within the memory, and the quantized rows within their region.',
			{
				code: 'ARGUMENT',
				context: { weight, format, rows, columns, input, output, stride, count, length },
			},
		)
	}
	return [
		weight,
		quantized ? layout.quantized : 4 * (layout.activations + input),
		4 * (layout.activations + output),
		rows,
		columns,
		count,
		stride,
	]
}

/**
 * Builds the activation quantizer's arguments for a multiply command whose `ACTIVATION_FORMATS`
 * format quantizes, refusing a command `buildMultiplyArguments` refuses, with the `ARGUMENT` code.
 *
 * @remarks
 * It returns the input rows' byte address, the quantized region's byte address, `columns`, and
 * `count`: the arguments of the kernel's `quantizeQ8_0` or `quantizeQ8_K` export, or of the
 * reference that writes the same bytes.
 *
 * @example
 * ```ts
 * buildQuantizeArguments(context, command)[2] === command.columns // true
 * ```
 */
export function buildQuantizeArguments(
	context: ExecutorContext | VisionContext,
	command: MultiplyCommand,
): readonly [number, number, number, number] {
	const [, quantized] = buildMultiplyArguments(context, command)
	const activations =
		'projector' in context
			? computeVisionLayout(context.projector, context.limit).activations
			: (context.offset ?? 0) + computeActivationOffset(context.architecture, context.limit)
	return [4 * (activations + command.input), quantized, command.columns, command.count]
}

/**
 * Reads a projector file's metadata array of numbers stored as `float32` or `float64` values.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the key holds another encoding.
 *
 * @param metadata - The file's metadata
 * @param key - The key to read
 * @returns The numbers, or undefined when the key is absent
 *
 * @example
 * ```ts
 * readProjectorNumbers(metadata, 'clip.vision.image_mean') // [0.5, 0.5, 0.5]
 * ```
 */
export function readProjectorNumbers(
	metadata: ReadonlyMap<string, GGUFValue>,
	key: string,
): readonly number[] | undefined {
	const value = metadata.get(key)
	if (value === undefined) return undefined
	if (value.encoding === 'array' && (value.element === 'float32' || value.element === 'float64')) {
		return value.value
	}
	throw new InferError(
		`The ${quoteFaultText(key)} metadata key holds a ${value.encoding} value; it holds an array of floats.`,
		{ code: 'FORMAT', context: { key, encoding: value.encoding } },
	)
}

/**
 * Reads a vision encoder's shape from a projector file's `clip.*` metadata.
 *
 * @remarks
 * The file must be llama.cpp's `clip` projector of a vision encoder whose graph is `qwen3vl_merger`,
 * with `clip.use_gelu` true and no deepstack block, the graph `tools/mtmd/models/qwen3vl.cpp` builds
 * and the encoder runs. Every key `PROJECTOR_KEYS` names is required. Thrown with the `FORMAT` code
 * when a key is missing or holds another encoding, the file names another graph, a count is not a
 * positive integer, the heads do not divide the dimension into heads whose width is a multiple of 4,
 * which the two-axis rotary turns by quarters, the patch does not divide the image size, the mean or
 * the scale is not three finite numbers with no zero scale, or the epsilon is not positive and
 * finite.
 *
 * @param metadata - The projector file's metadata
 * @returns The encoder's shape
 *
 * @example
 * ```ts
 * readProjector(header.metadata).dimension // 768, for Qwen3.5-0.8B's projector
 * ```
 */
export function readProjector(metadata: ReadonlyMap<string, GGUFValue>): Projector {
	const architecture = requireMetadata(
		readMetadataString(metadata, GGUF_KEYS.architecture),
		GGUF_KEYS.architecture,
	)
	const vision = readMetadataBoolean(metadata, CLIP_KEYS.vision)
	const graph = readMetadataString(metadata, CLIP_KEYS.projector)
	const gelu = readMetadataBoolean(metadata, CLIP_KEYS.gelu)
	const deepstack = readMetadataBooleans(metadata, CLIP_KEYS.deepstack) ?? []
	if (
		architecture !== CLIP_ARCHITECTURE ||
		vision !== true ||
		graph !== CLIP_PROJECTOR ||
		gelu !== true ||
		deepstack.includes(true)
	) {
		throw new InferError(
			`The file is no ${CLIP_ARCHITECTURE} projector the encoder runs: it reads a vision encoder of type ${JSON.stringify(CLIP_PROJECTOR)} with ${CLIP_KEYS.gelu} true and no deepstack block.`,
			{
				code: 'FORMAT',
				context: {
					architecture,
					vision,
					projector: graph,
					gelu,
					deepstack: deepstack.filter(Boolean).length,
				},
			},
		)
	}
	const projector: Projector = {
		dimension: requireMetadata(
			readMetadataInteger(metadata, PROJECTOR_KEYS.dimension),
			PROJECTOR_KEYS.dimension,
		),
		layers: requireMetadata(
			readMetadataInteger(metadata, PROJECTOR_KEYS.layers),
			PROJECTOR_KEYS.layers,
		),
		heads: requireMetadata(
			readMetadataInteger(metadata, PROJECTOR_KEYS.heads),
			PROJECTOR_KEYS.heads,
		),
		width: requireMetadata(
			readMetadataInteger(metadata, PROJECTOR_KEYS.width),
			PROJECTOR_KEYS.width,
		),
		projection: requireMetadata(
			readMetadataInteger(metadata, PROJECTOR_KEYS.projection),
			PROJECTOR_KEYS.projection,
		),
		patch: requireMetadata(
			readMetadataInteger(metadata, PROJECTOR_KEYS.patch),
			PROJECTOR_KEYS.patch,
		),
		merge: requireMetadata(
			readMetadataInteger(metadata, PROJECTOR_KEYS.merge),
			PROJECTOR_KEYS.merge,
		),
		size: requireMetadata(readMetadataInteger(metadata, PROJECTOR_KEYS.size), PROJECTOR_KEYS.size),
		epsilon: requireMetadata(
			readMetadataNumber(metadata, PROJECTOR_KEYS.epsilon),
			PROJECTOR_KEYS.epsilon,
		),
		mean: requireMetadata(readProjectorNumbers(metadata, PROJECTOR_KEYS.mean), PROJECTOR_KEYS.mean),
		scale: requireMetadata(
			readProjectorNumbers(metadata, PROJECTOR_KEYS.scale),
			PROJECTOR_KEYS.scale,
		),
	}
	const { dimension, layers, heads, width, projection, patch, merge, size, epsilon, mean, scale } =
		projector
	if (
		![dimension, layers, heads, width, projection, patch, merge, size].every((count) =>
			matchesCount(count, 1),
		) ||
		dimension % heads !== 0 ||
		(dimension / heads) % 4 !== 0 ||
		size % patch !== 0 ||
		mean.length !== 3 ||
		scale.length !== 3 ||
		![...mean, ...scale].every(Number.isFinite) ||
		scale.includes(0) ||
		!(epsilon > 0) ||
		!Number.isFinite(epsilon)
	) {
		throw new InferError(
			'The clip metadata describes no vision encoder the runtime reads: each count is a positive integer, the heads divide the dimension into heads whose width is a multiple of 4, the patch divides the image size, the mean and the scale are three finite numbers with no zero scale, and the epsilon is positive and finite.',
			{ code: 'FORMAT', context: { ...projector } },
		)
	}
	return projector
}

/**
 * Computes where every region of a vision encoder's memory that a projector's shape and a token
 * limit fix sits: the activations, the quantized activations, and where the weights begin.
 *
 * @remarks
 * The activations sit from element 0, their rows in the order `VisionLayout` names: `merge * merge *
 * limit` patch rows each for `patches`, `residual`, `normed`, `projected`, `attended`, and `up`, and
 * `limit` token rows each for `merged` and `output`. The quantized region follows on a
 * `MEMORY_ALIGNMENT` boundary and holds no byte, so the weights begin there.
 *
 * @param projector - The encoder's shape
 * @param limit - The most image tokens one encode admits
 * @returns The layout
 *
 * @example
 * ```ts
 * computeVisionLayout(projector, 1024).residual // 3_145_728, for Qwen3.5-0.8B's projector
 * ```
 */
export function computeVisionLayout(projector: Projector, limit: number): VisionLayout {
	const { dimension, width, projection, patch, merge } = projector
	const patches = merge * merge * limit
	const residual = patches * 3 * patch * patch
	const normed = residual + patches * dimension
	const projected = normed + patches * dimension
	const attended = projected + 3 * patches * dimension
	const up = attended + patches * dimension
	const merged = up + patches * width
	const output = merged + patches * dimension
	const quantized = 4 * alignOffset(output + limit * projection, MEMORY_ALIGNMENT)
	return {
		activations: 0,
		patches: 0,
		residual,
		normed,
		projected,
		attended,
		up,
		merged,
		output,
		quantized,
		weights: quantized,
	}
}

/**
 * Lists the tensors a projector's vision encoder reads, with the extents each holds, in the order
 * `computeProjectorLayout` places them.
 *
 * @remarks
 * The order is the patch convolution's two kernels and its bias, the position embedding, each
 * block's `ln1`, `attn_qkv`, `attn_out`, `ln2`, `ffn_up`, and `ffn_down` tensors, each weight before
 * its bias, then `v.post_ln`, `mm.0`, and `mm.2`. Each extent list is innermost first, as a GGUF
 * record holds it, so a matrix lists its columns and then its rows.
 *
 * @param projector - The encoder's shape
 * @returns Each tensor's name and extents
 *
 * @example
 * ```ts
 * listProjectorShapes(projector)[0] // ['v.patch_embd.weight', [16, 16, 3, 768]]
 * ```
 */
export function listProjectorShapes(
	projector: Projector,
): ReadonlyArray<readonly [name: string, dimensions: readonly number[]]> {
	const { dimension, layers, width, projection, patch, merge, size } = projector
	const hidden = merge * merge * dimension
	const kernel = [patch, patch, 3, dimension]
	return [
		['v.patch_embd.weight', kernel],
		['v.patch_embd.weight.1', kernel],
		['v.patch_embd.bias', [dimension]],
		['v.position_embd.weight', [dimension, (size / patch) ** 2]],
		...Array.from(
			{ length: layers },
			(_, layer): ReadonlyArray<readonly [string, readonly number[]]> => [
				[`v.blk.${layer}.ln1.weight`, [dimension]],
				[`v.blk.${layer}.ln1.bias`, [dimension]],
				[`v.blk.${layer}.attn_qkv.weight`, [dimension, 3 * dimension]],
				[`v.blk.${layer}.attn_qkv.bias`, [3 * dimension]],
				[`v.blk.${layer}.attn_out.weight`, [dimension, dimension]],
				[`v.blk.${layer}.attn_out.bias`, [dimension]],
				[`v.blk.${layer}.ln2.weight`, [dimension]],
				[`v.blk.${layer}.ln2.bias`, [dimension]],
				[`v.blk.${layer}.ffn_up.weight`, [dimension, width]],
				[`v.blk.${layer}.ffn_up.bias`, [width]],
				[`v.blk.${layer}.ffn_down.weight`, [width, dimension]],
				[`v.blk.${layer}.ffn_down.bias`, [dimension]],
			],
		).flat(),
		['v.post_ln.weight', [dimension]],
		['v.post_ln.bias', [dimension]],
		['mm.0.weight', [hidden, hidden]],
		['mm.0.bias', [hidden]],
		['mm.2.weight', [hidden, projection]],
		['mm.2.bias', [projection]],
	]
}

/**
 * Computes where every weight of a projector's vision encoder sits in the encoder's memory, from the
 * byte where `computeVisionLayout` begins the weights.
 *
 * @remarks
 * Every tensor takes 32-bit floats, an `F16` or `BF16` one widened on load, in the order
 * `listProjectorShapes` lists, each starting on a 64-byte boundary. A matrix's rows are its outermost
 * extent, so each patch kernel holds `dimension` rows of `patch * patch * 3` values. Thrown with the
 * `FORMAT` code when the tensors lack one the forward reads, hold one of other extents, hold one in a
 * format other than `F32`, `F16`, or `BF16`, or hold `VISION_PRE_NORM`, a normalization before the
 * blocks that the encoder does not run.
 *
 * @param projector - The encoder's shape
 * @param limit - The most image tokens one encode admits
 * @param tensors - The projector file's tensor records
 * @returns The layout; its `length` is the memory's bytes
 *
 * @example
 * ```ts
 * computeProjectorLayout(projector, 1024, header.tensors).blocks.length === projector.layers // true
 * ```
 */
export function computeProjectorLayout(
	projector: Projector,
	limit: number,
	tensors: readonly GGUFTensor[],
): ProjectorLayout {
	const named = new Map(tensors.map((tensor) => [tensor.name, tensor]))
	if (named.has(VISION_PRE_NORM)) {
		throw new InferError(
			`The file holds ${quoteFaultText(VISION_PRE_NORM)}, a normalization before the blocks that the encoder does not run.`,
			{ code: 'FORMAT', context: { name: VISION_PRE_NORM } },
		)
	}
	const shapes = listProjectorShapes(projector)
	const sizes = shapes.map(([name, dimensions]) => {
		const tensor = named.get(name)
		if (tensor === undefined) {
			throw new InferError(`The file lacks the tensor ${quoteFaultText(name)}.`, {
				code: 'FORMAT',
				context: { name },
			})
		}
		if (!matchesElements(tensor.dimensions, dimensions)) {
			throw new InferError(
				`The tensor ${quoteFaultText(name)} has extents [${tensor.dimensions.join(', ')}]; the encoder reads [${dimensions.join(', ')}].`,
				{ code: 'FORMAT', context: { name, dimensions: tensor.dimensions, expected: dimensions } },
			)
		}
		if (tensor.format !== 'F32' && tensor.format !== 'F16' && tensor.format !== 'BF16') {
			throw new InferError(
				`The tensor ${quoteFaultText(name)} is stored as ${tensor.format}; the encoder reads F32, F16, and BF16 tensors.`,
				{ code: 'FORMAT', context: { name, format: tensor.format } },
			)
		}
		return 4 * computeElements(dimensions)
	})
	const offsets = new Float64Array(sizes.length)
	let next = computeVisionLayout(projector, limit).weights
	for (let index = 0; index < sizes.length; index += 1) {
		offsets[index] = next
		next = alignOffset(next + (sizes[index] ?? 0), 4 * MEMORY_ALIGNMENT)
	}
	const regions = shapes.map(([, dimensions], index): MatrixLayout => ({
		offset: offsets[index] ?? 0,
		format: 'F32',
		rows: dimensions.length > 1 ? (dimensions.at(-1) ?? 1) : 1,
	}))
	const empty: MatrixLayout = { offset: 0, format: 'F32', rows: 0 }
	const [first = empty, second = empty, bias = empty, position = empty] = regions
	const tail = regions.slice(4 + 12 * projector.layers)
	const [gain = empty, shift = empty, hidden = empty, hiddenBias = empty, output = empty] = tail
	const outputBias = tail[5] ?? empty
	return {
		patch: [first, second],
		bias: bias.offset,
		position: position.offset,
		blocks: Array.from({ length: projector.layers }, (_, layer): VisionBlockLayout => {
			const [
				attention = empty,
				attentionBias = empty,
				projection = empty,
				projectionBias = empty,
				attended = empty,
				attendedBias = empty,
				feedforward = empty,
				feedforwardBias = empty,
				up = empty,
				upBias = empty,
				down = empty,
				downBias = empty,
			] = regions.slice(4 + 12 * layer, 16 + 12 * layer)
			return {
				attention: { gain: attention.offset, bias: attentionBias.offset },
				projection: { matrix: projection, bias: projectionBias.offset },
				output: { matrix: attended, bias: attendedBias.offset },
				feedforward: { gain: feedforward.offset, bias: feedforwardBias.offset },
				up: { matrix: up, bias: upBias.offset },
				down: { matrix: down, bias: downBias.offset },
			}
		}),
		norm: { gain: gain.offset, bias: shift.offset },
		hidden: { matrix: hidden, bias: hiddenBias.offset },
		output: { matrix: output, bias: outputBias.offset },
		length: next,
	}
}

/**
 * Lists every region of a projector layout, in the order `listProjectorShapes` lists the tensors
 * they hold: each matrix as its layout, and each gain, bias, and table as one `F32` row at its byte
 * offset.
 *
 * @param weights - Where the projector's weights sit
 * @returns The regions, in tensor order
 *
 * @example
 * ```ts
 * listProjectorRegions(weights).length === listProjectorShapes(projector).length // true
 * ```
 */
export function listProjectorRegions(weights: ProjectorLayout): readonly MatrixLayout[] {
	const entries: ReadonlyArray<number | MatrixLayout> = [
		...weights.patch,
		weights.bias,
		weights.position,
		...weights.blocks.flatMap((block) => [
			block.attention.gain,
			block.attention.bias,
			block.projection.matrix,
			block.projection.bias,
			block.output.matrix,
			block.output.bias,
			block.feedforward.gain,
			block.feedforward.bias,
			block.up.matrix,
			block.up.bias,
			block.down.matrix,
			block.down.bias,
		]),
		weights.norm.gain,
		weights.norm.bias,
		weights.hidden.matrix,
		weights.hidden.bias,
		weights.output.matrix,
		weights.output.bias,
	]
	return entries.map((entry): MatrixLayout =>
		typeof entry === 'number' ? { offset: entry, format: 'F32', rows: 1 } : entry,
	)
}

/**
 * Writes a projector file's vision weights into an encoder's memory where a projector layout places
 * them, each tensor as 32-bit floats.
 *
 * @remarks
 * An `F32` tensor is copied as its stored bytes, and an `F16` or `BF16` one widened. The layout must
 * come from `computeProjectorLayout` over the same header, which refuses a missing tensor, one of
 * other extents, and one of another format. Thrown with the `FORMAT` code when the header lacks a
 * tensor the layout places, and with the `ARGUMENT` code when the layout places another number of
 * regions than the header's projector reads.
 *
 * @param memory - The encoder's memory, at least `weights.length` bytes long
 * @param bytes - The whole projector file
 * @param header - The file's header
 * @param weights - Where the weights go
 *
 * @example
 * ```ts
 * writeProjectorWeights(memory, bytes, header, computeProjectorLayout(projector, 1024, header.tensors))
 * ```
 */
export function writeProjectorWeights(
	memory: WebAssembly.Memory,
	bytes: Uint8Array,
	header: GGUFHeader,
	weights: ProjectorLayout,
): void {
	const target = new Uint8Array(memory.buffer)
	const named = new Map(header.tensors.map((tensor) => [tensor.name, tensor]))
	const shapes = listProjectorShapes(readProjector(header.metadata))
	const regions = listProjectorRegions(weights)
	if (shapes.length !== regions.length) {
		throw new InferError(
			`The layout places ${regions.length} regions; the file's projector reads ${shapes.length} tensors.`,
			{ code: 'ARGUMENT', context: { regions: regions.length, tensors: shapes.length } },
		)
	}
	for (const [index, [name]] of shapes.entries()) {
		const tensor = named.get(name)
		if (tensor === undefined) {
			throw new InferError(`The file lacks the tensor ${quoteFaultText(name)}.`, {
				code: 'FORMAT',
				context: { name },
			})
		}
		const source = bytes.subarray(
			header.offset + tensor.offset,
			header.offset + tensor.offset + computeTensorBytes(tensor),
		)
		target.set(
			tensor.format === 'F32' ? source : new Uint8Array(widenTensor(source, tensor.format).buffer),
			regions[index]?.offset ?? 0,
		)
	}
}

/**
 * Refuses a vision context an executor cannot run an encoder's multiplies over, with the `ARGUMENT`
 * code.
 *
 * @remarks
 * The projector's counts and the limit must be positive integers, the heads must divide the
 * dimension into heads whose width is a multiple of 4, the patch must divide the image size, and the
 * memory must hold the activation rows `computeVisionLayout` places.
 *
 * @param context - The vision context
 *
 * @example
 * ```ts
 * checkVisionContext({ ...context, limit: 0 }) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkVisionContext(context: VisionContext): void {
	const { projector, limit, memory } = context
	const { dimension, layers, heads, width, projection, patch, merge, size } = projector
	const counts = { dimension, layers, heads, width, projection, patch, merge, size, limit }
	const invalid = Object.entries(counts).filter(([, count]) => !matchesCount(count, 1))
	if (invalid.length > 0) {
		throw new InferError(
			`The vision context needs positive integers; ${invalid.map(([key]) => key).join(', ')} is not one.`,
			{ code: 'ARGUMENT', context: counts },
		)
	}
	if (dimension % heads !== 0 || (dimension / heads) % 4 !== 0 || size % patch !== 0) {
		throw new InferError(
			`The projector needs its ${heads} heads to divide its dimension of ${dimension} into heads whose width is a multiple of 4, and its patch of ${patch} to divide its image size of ${size}.`,
			{ code: 'ARGUMENT', context: { dimension, heads, patch, size } },
		)
	}
	const needed = computeVisionLayout(projector, limit).weights
	if (memory.buffer.byteLength < needed) {
		throw new InferError(
			`The memory holds ${memory.buffer.byteLength} bytes; the encoder's activation rows need at least ${needed}.`,
			{ code: 'ARGUMENT', context: { bytes: memory.buffer.byteLength, needed } },
		)
	}
}

/**
 * Refuses a command a vision context cannot run, with the `ARGUMENT` code, and narrows the context
 * to a decoder's otherwise.
 *
 * @remarks
 * A vision memory holds no decoder cache, so an executor started on a vision context runs `multiply`
 * and the pass of a `VisionAttendCommand`, and refuses a decoder's `attend`, `gate`, `convolve`, and
 * `recur`.
 *
 * @param context - The context the executor started on
 * @param command - The command's name, named in the refusal
 *
 * @example
 * ```ts
 * checkVisionCommand(visionContext, 'attend') // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkVisionCommand(
	context: ExecutorContext | VisionContext,
	command: string,
): asserts context is ExecutorContext {
	if ('projector' in context) {
		throw new InferError(
			`An executor started on a vision context runs multiply and the vision attention pass; this ${command} reads a decoder's cache.`,
			{ code: 'ARGUMENT', context: { command } },
		)
	}
}

/**
 * Computes the order a vision encoder reads an image's patches in: by token row, token column, row
 * within the token, and column within the token, as llama.cpp's `qwen3vl` graph reorders them.
 *
 * @remarks
 * A token merges a square of `merge * merge` patches, so the patches of one token sit together, as
 * the merger reads them. Entry `s` holds the row and column of the patch at position `s`
 * (`tools/mtmd/models/qwen3vl.cpp:18-31`, `mtmd-subcontext.cpp:1159-1180`).
 *
 * @param columns - The patches across, a multiple of `merge`
 * @param rows - The patches down, a multiple of `merge`
 * @param merge - The side, in patches, of one token's square
 * @returns Each position's patch row and column
 *
 * @example
 * ```ts
 * computePatchOrder(4, 2, 2).slice(0, 5) // [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2]]
 * ```
 */
export function computePatchOrder(
	columns: number,
	rows: number,
	merge: number,
): ReadonlyArray<readonly [row: number, column: number]> {
	const across = columns / merge
	const square = merge * merge
	return Array.from({ length: columns * rows }, (_, index): readonly [number, number] => {
		const token = Math.floor(index / square)
		const within = index - token * square
		const line = Math.floor(token / across)
		const step = Math.floor(within / merge)
		return [line * merge + step, (token - line * across) * merge + (within - step * merge)]
	})
}

/**
 * Writes a prepared image's patch input rows, one per patch in `computePatchOrder`'s order, each the
 * patch's `patch * patch * 3` values by channel, row, and column, as llama.cpp's `im2col` reads them
 * for the patch convolution.
 *
 * @param view - The memory's 32-bit floats
 * @param offset - The element offset of the first row
 * @param image - The prepared image, whose sides are multiples of the projector's `patch * merge`
 * @param projector - The encoder's shape
 *
 * @example
 * ```ts
 * writePatchRows(view, layout.activations + layout.patches, image, projector)
 * ```
 */
export function writePatchRows(
	view: Float32Array,
	offset: number,
	image: ImageTensor,
	projector: Projector,
): void {
	const { patch, merge } = projector
	const { width, height } = image.grid
	const area = patch * patch
	const span = 3 * area
	const plane = width * height
	for (const [position, [row, column]] of computePatchOrder(
		width / patch,
		height / patch,
		merge,
	).entries()) {
		for (let item = 0; item < span; item += 1) {
			const channel = Math.floor(item / area)
			const rest = item - channel * area
			const line = Math.floor(rest / patch)
			view[offset + position * span + item] =
				image.values[
					channel * plane + (row * patch + line) * width + column * patch + (rest - line * patch)
				] ?? 0
		}
	}
}

/**
 * Computes the position embedding of an image's patches, in `computePatchOrder`'s order: the
 * projector's grid resized to the image's patch grid, as llama.cpp's `qwen3vl` graph resizes it.
 *
 * @remarks
 * The table holds a square grid of `size / patch` patches a side, row by row, `dimension` values a
 * patch. A grid of the table's side is copied unchanged. Any other grid is resized bilinearly with
 * aligned corners and no antialiasing, in single precision, as `ggml_compute_forward_upscale_f32`
 * computes it (`ggml-cpu/ops.cpp:8340-8353, 8432-8468`, `tools/mtmd/mtmd-graph.cpp:82-102`).
 *
 * @param view - The memory's 32-bit floats
 * @param table - The element offset of the projector's position embedding
 * @param projector - The encoder's shape
 * @param columns - The patches across
 * @param rows - The patches down
 * @returns A fresh array of `columns * rows * dimension` values
 *
 * @example
 * ```ts
 * computePatchPositions(view, weights.position / 4, projector, 40, 30).length // 40 * 30 * 768
 * ```
 */
export function computePatchPositions(
	view: Float32Array,
	table: number,
	projector: Projector,
	columns: number,
	rows: number,
): Float32Array<ArrayBuffer> {
	const { dimension, merge, patch, size } = projector
	const side = size / patch
	const order = computePatchOrder(columns, rows, merge)
	const length = order.length * dimension
	if (columns === side && rows === side) {
		return Float32Array.from({ length }, (_, at) => {
			const position = Math.floor(at / dimension)
			const [row = 0, column = 0] = order[position] ?? []
			return view[table + (row * side + column) * dimension + (at - position * dimension)] ?? 0
		})
	}
	const across = Math.fround(columns > 1 && side > 1 ? (columns - 1) / (side - 1) : columns / side)
	const down = Math.fround(rows > 1 && side > 1 ? (rows - 1) / (side - 1) : rows / side)
	return Float32Array.from({ length }, (_, at) => {
		const position = Math.floor(at / dimension)
		const lane = at - position * dimension
		const [row = 0, column = 0] = order[position] ?? []
		const y = Math.fround(row / down)
		const x = Math.fround(column / across)
		const top = Math.max(0, Math.min(Math.floor(y), side - 1))
		const bottom = Math.max(0, Math.min(Math.floor(y) + 1, side - 1))
		const left = Math.max(0, Math.min(Math.floor(x), side - 1))
		const right = Math.max(0, Math.min(Math.floor(x) + 1, side - 1))
		const dy = Math.max(0, Math.min(Math.fround(y - top), 1))
		const dx = Math.max(0, Math.min(Math.fround(x - left), 1))
		const a = view[table + (top * side + left) * dimension + lane] ?? 0
		const b = view[table + (top * side + right) * dimension + lane] ?? 0
		const c = view[table + (bottom * side + left) * dimension + lane] ?? 0
		const d = view[table + (bottom * side + right) * dimension + lane] ?? 0
		const ex = Math.fround(1 - dx)
		const ey = Math.fround(1 - dy)
		const ab = Math.fround(
			Math.fround(Math.fround(a * ex) * ey) + Math.fround(Math.fround(b * dx) * ey),
		)
		return Math.fround(
			Math.fround(ab + Math.fround(Math.fround(c * ex) * dy)) +
				Math.fround(Math.fround(d * dx) * dy),
		)
	})
}

/**
 * Computes the two-axis rotary's cosine and sine for each patch and pair, in `computePatchOrder`'s
 * order, as llama.cpp's vision rotary computes them.
 *
 * @remarks
 * Pair `i` of a head turns elements `i` and `i + head / 2`. A pair below `head / 4` turns by the
 * patch's row, and every other pair by its column, each angle the position times `scale^j`, where
 * `j` counts the pairs from the first of its quarter and `scale` is `VISION_THETA^(-4 / head)`. Each
 * angle is the position multiplied by `scale` once per step in single precision, as
 * `ggml_mrope_cache_init` with its independent sections steps it (`ggml-cpu/ops.cpp:6351-6418,
 * 6503`; `tools/mtmd/models/qwen3vl.cpp:103-109`). The cosine and sine are the host's `Math.cos` and
 * `Math.sin`, stored in single precision. Entry `position * head + 2 * i` holds pair `i`'s cosine,
 * and the entry after it its sine.
 *
 * @param head - The width of one head, a multiple of 4
 * @param columns - The patches across
 * @param rows - The patches down
 * @param merge - The side, in patches, of one token's square
 * @returns A fresh array of `columns * rows * head` values
 *
 * @example
 * ```ts
 * computePatchAngles(64, 40, 30, 2).length // 40 * 30 * 64
 * ```
 */
export function computePatchAngles(
	head: number,
	columns: number,
	rows: number,
	merge: number,
): Float32Array<ArrayBuffer> {
	const order = computePatchOrder(columns, rows, merge)
	const quarter = head / 4
	const scale = Math.fround(VISION_THETA ** Math.fround(-2 / (head / 2)))
	return Float32Array.from({ length: order.length * head }, (_, at) => {
		const position = Math.floor(at / head)
		const slot = at - position * head
		const pair = Math.floor(slot / 2)
		const [row = 0, column = 0] = order[position] ?? []
		const start = pair < quarter ? row : column
		const steps = pair < quarter ? pair : pair - quarter
		const angle = Array.from({ length: steps }).reduce<number>(
			(theta) => Math.fround(theta * scale),
			start,
		)
		return slot % 2 === 0 ? Math.cos(angle) : Math.sin(angle)
	})
}

/**
 * Turns the query and key heads of an encoder's fused projection rows by the two-axis rotary, in
 * place, as llama.cpp's `rotate_pairs` turns a vision rotary's pairs.
 *
 * @remarks
 * Each row holds the queries, the keys, and the values, `heads * head` values each. The pair `(a, b)`
 * of elements `i` and `i + head / 2` becomes `(a cos − b sin, a sin + b cos)`, each product and sum
 * rounded to single precision (`ggml-cpu/ops.cpp:6422-6439, 6574-6576`).
 *
 * @param view - The memory's 32-bit floats
 * @param offset - The element offset of the first fused row
 * @param angles - The angles `computePatchAngles` gives for the image
 * @param count - The number of rows
 * @param heads - The heads of each of the queries and the keys
 * @param head - The width of one head
 *
 * @example
 * ```ts
 * rotatePatchRows(view, layout.projected, angles, count, 12, 64)
 * ```
 */
export function rotatePatchRows(
	view: Float32Array,
	offset: number,
	angles: Float32Array,
	count: number,
	heads: number,
	head: number,
): void {
	const stride = 3 * heads * head
	const half = head / 2
	for (let item = 0; item < 2 * heads * count; item += 1) {
		const position = Math.floor(item / (2 * heads))
		const base = offset + position * stride + (item - position * 2 * heads) * head
		for (let pair = 0; pair < half; pair += 1) {
			const cosine = angles[position * head + 2 * pair] ?? 0
			const sine = angles[position * head + 2 * pair + 1] ?? 0
			const first = view[base + pair] ?? 0
			const second = view[base + pair + half] ?? 0
			view[base + pair] = Math.fround(first * cosine) - Math.fround(second * sine)
			view[base + pair + half] = Math.fround(first * sine) + Math.fround(second * cosine)
		}
	}
}

/**
 * Writes rows layer-normalized, multiplied by a gain, and shifted by a bias, in single precision, as
 * llama.cpp's scalar `ggml_norm`, `ggml_mul`, and `ggml_add` compute them.
 *
 * @remarks
 * Each row's mean is its double precision sum, rounded, over the width; each centered value is
 * rounded; the variance is the double precision sum of the rounded squares over the width; and the
 * scale is `1 / √(variance + epsilon)`, every step rounded to single precision
 * (`ggml-cpu/ops.cpp:4133-4176`, `ggml-cpu/vec.cpp:628-702`). Each element is then the rounded
 * product of its centered value and the scale, times its gain, plus its bias, each step rounded.
 *
 * @param view - The memory's 32-bit floats
 * @param gain - The element offset of the gains
 * @param bias - The element offset of the biases
 * @param source - The element offset of the first row read
 * @param target - The element offset of the first row written
 * @param rows - The number of rows
 * @param width - The width of one row
 * @param epsilon - The normalization's epsilon
 *
 * @example
 * ```ts
 * writeLayerNormRows(view, block.attention.gain / 4, block.attention.bias / 4, residual, normed, count, 768, 1e-6)
 * ```
 */
export function writeLayerNormRows(
	view: Float32Array,
	gain: number,
	bias: number,
	source: number,
	target: number,
	rows: number,
	width: number,
	epsilon: number,
): void {
	for (let row = 0; row < rows; row += 1) {
		const start = source + row * width
		let sum = 0
		for (let lane = 0; lane < width; lane += 1) sum += view[start + lane] ?? 0
		const mean = Math.fround(Math.fround(sum) / width)
		const centered = Float32Array.from(
			{ length: width },
			(_, lane) => (view[start + lane] ?? 0) - mean,
		)
		let squares = 0
		for (let lane = 0; lane < width; lane += 1) {
			squares += Math.fround((centered[lane] ?? 0) * (centered[lane] ?? 0))
		}
		const scale = Math.fround(
			1 / Math.fround(Math.sqrt(Math.fround(Math.fround(squares / width) + epsilon))),
		)
		for (let lane = 0; lane < width; lane += 1) {
			view[target + row * width + lane] =
				Math.fround(Math.fround((centered[lane] ?? 0) * scale) * (view[gain + lane] ?? 0)) +
				(view[bias + lane] ?? 0)
		}
	}
}

/**
 * Computes llama.cpp's table GELU of a single-precision number on the CPU.
 *
 * @remarks
 * At or below `-GELU_LIMIT` it returns 0, and at or above `GELU_LIMIT` the number itself. Otherwise
 * it rounds the number to half precision, takes the tanh GELU `0.5x(1 + tanh(√(2/π) x (1 +
 * 0.044715x²)))` of that value with every step in single precision, and rounds the result to half
 * precision, which is the entry `ggml_table_gelu_f16` holds (`ggml-cpu/vec.h:992-999, 1029-1043`,
 * `ggml-cpu.c:3927-3935`). The tanh is the host's `Math.tanh`, rounded to single precision.
 *
 * @param value - The number
 * @returns The GELU, a half-precision value
 *
 * @example
 * ```ts
 * computeGELU(0) // 0
 * computeGELU(12) // 12
 * ```
 */
export function computeGELU(value: number): number {
	if (value <= -GELU_LIMIT) return 0
	if (value >= GELU_LIMIT) return value
	const x = roundHalf(Math.fround(value))
	const inner = Math.fround(
		Math.fround(GELU_SCALE * x) *
			Math.fround(1 + Math.fround(Math.fround(GELU_COEFFICIENT * x) * x)),
	)
	return roundHalf(
		Math.fround(Math.fround(0.5 * x) * Math.fround(1 + Math.fround(Math.tanh(inner)))),
	)
}

/**
 * Builds the table of `computeGELU` at every half-precision value, indexed by the value's 16 bits.
 *
 * @remarks
 * Entry `bits` holds what `computeGELU` returns for every number strictly between `-GELU_LIMIT`
 * and `GELU_LIMIT` that rounds to that half-precision value: `computeGELU(widenHalf(bits))`, and at
 * `±GELU_LIMIT` the GELU of a number inside the limit that rounds to it, because `computeGELU`
 * returns 0 at `-GELU_LIMIT` itself where the rounded tanh form gives -0. 65,536 entries in 256 KB.
 *
 * @returns The table
 *
 * @example
 * ```ts
 * buildGELUTable()[0x3c00] // 0.84130859375, the GELU of 1
 * ```
 */
export function buildGELUTable(): Float32Array<ArrayBuffer> {
	return Float32Array.from({ length: 0x1_0000 }, (_, bits) => {
		const value = widenHalf(bits)
		return computeGELU(Math.abs(value) === GELU_LIMIT ? value * (1 - 2 ** -24) : value)
	})
}

/**
 * Computes `computeGELU` of a single-precision number through the table `buildGELUTable` builds.
 *
 * @remarks
 * It returns what `computeGELU` returns for the same number, bit for bit: 0 at or below
 * `-GELU_LIMIT`, the number itself at or above `GELU_LIMIT`, and otherwise the table's entry at the
 * half-precision bits `narrowHalf` rounds the number to.
 *
 * @param table - The table `buildGELUTable` builds
 * @param value - The number, a single-precision value
 * @param bits - The number's 32 bits
 * @returns The GELU, a half-precision value
 *
 * @example
 * ```ts
 * computeTableGELU(buildGELUTable(), 1, 0x3f80_0000) // 0.84130859375
 * ```
 */
export function computeTableGELU(table: Float32Array, value: number, bits: number): number {
	if (value <= -GELU_LIMIT) return 0
	if (value >= GELU_LIMIT) return value
	return table[narrowHalf(bits)] ?? Number.NaN
}

/**
 * Refuses encoder options that an encoder cannot run over, with the `ARGUMENT` code, naming every
 * fault in one refusal.
 *
 * @remarks
 * It refuses first as `checkContext` states, for a vision context no executor starts on. Then it
 * reads these faults from the options alone: a `digest` that is not 64 lowercase hexadecimal
 * characters, a memory that holds fewer bytes than the `weights` layout's `length`, and an executor
 * whose `shared` is `true` over a memory that is not shared.
 *
 * @param options - The encoder's options
 *
 * @example
 * ```ts
 * checkEncoderOptions({ ...options, digest: 'abc' }) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkEncoderOptions(options: EncoderOptions): void {
	const { context, weights, executor, digest } = options
	checkContext(context)
	const bytes = context.memory.buffer.byteLength
	checkFaults(
		[
			[
				{ digest },
				isString(digest) && SHA256_PATTERN.test(digest),
				`digest is ${isString(digest) ? quoteFaultText(digest) : `of type ${typeof digest}`}, not 64 lowercase hexadecimal characters`,
			],
			[
				{ bytes, needed: weights.length },
				bytes >= weights.length,
				`the memory holds ${bytes} bytes, fewer than the ${weights.length} its weight layout places`,
			],
			[
				{ shared: executor.shared },
				!executor.shared || isSharedArrayBuffer(context.memory.buffer),
				'the executor needs a shared memory, and the memory is not shared',
			],
		],
		(named) => `An encoder refuses its options: ${named}.`,
	)
}

/**
 * Refuses a prepared image an encoder cannot read, with the `ARGUMENT` code, naming every fault in
 * one refusal.
 *
 * @remarks
 * The grid's sides must be positive multiples of the projector's `patch * merge`, its `columns` and
 * `rows` must count those multiples, its tokens must be at most `limit`, and `values` must be a
 * `Float32Array` of three planes of `width * height` values.
 *
 * @param image - The prepared image
 * @param projector - The encoder's shape
 * @param limit - The most image tokens one encode reads
 *
 * @example
 * ```ts
 * checkEncoderImage({ ...image, values: new Float32Array(1) }, projector, 1024) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkEncoderImage(image: ImageTensor, projector: Projector, limit: number): void {
	const { grid, values } = image
	const { width, height, columns, rows } = grid
	const side = projector.patch * projector.merge
	checkFaults(
		[
			[
				{ width, height },
				matchesCount(width, 1) &&
					matchesCount(height, 1) &&
					width % side === 0 &&
					height % side === 0,
				`the image of ${renderNumber(width)} by ${renderNumber(height)} pixels is no positive multiple of ${side} a side`,
			],
			[
				{ columns, rows },
				columns === width / side && rows === height / side,
				`the grid counts ${renderNumber(columns)} by ${renderNumber(rows)} tokens, not ${width / side} by ${height / side}`,
			],
			[
				{ tokens: columns * rows, limit },
				columns * rows <= limit,
				`the image takes ${columns * rows} tokens, more than the limit of ${limit}`,
			],
			[
				{ values: values instanceof Float32Array ? values.length : typeof values },
				values instanceof Float32Array && values.length === 3 * width * height,
				`values holds ${values instanceof Float32Array ? values.length : 'no Float32Array of'} values, not the ${3 * width * height} of three planes`,
			],
		],
		(named) => `An encoder refuses the image: ${named}.`,
	)
}

/**
 * Renders the name of the kernel export, and of the `THREAD_OPCODES` command, that multiplies weights
 * of a format.
 *
 * @example
 * ```ts
 * renderMultiplyExport('Q4_K') // 'multiplyQ4_K'
 * ```
 */
export function renderMultiplyExport(format: WeightFormat): keyof typeof THREAD_OPCODES {
	return format === 'F32' ? 'multiply' : (`multiply${format}` as const)
}

/**
 * Returns the kernel export and thread opcode name for a transposed multiply of `format`.
 *
 * @param format - The weight matrix storage format
 * @returns The export name
 *
 * @example
 * ```ts
 * renderMultiplyTransposeExport('Q4_K') // 'multiplyTransposeQ4_K'
 * ```
 */
export function renderMultiplyTransposeExport(format: WeightFormat): keyof typeof THREAD_OPCODES {
	return format === 'F32' ? 'multiplyTranspose' : (`multiplyTranspose${format}` as const)
}

/**
 * Splits a 64-bit IEEE-754 float into two signed 32-bit little-endian integer words so all WASM
 * kernel exports and `Int32Array` control slots carry uniform `i32` parameters.
 *
 * @param value - The 64-bit float to split
 * @returns `[low, high]` signed 32-bit integer words
 *
 * @example
 * ```ts
 * splitFloat64(0) // [0, 0]
 * ```
 */
export function splitFloat64(value: number): readonly [low: number, high: number] {
	const buffer = new ArrayBuffer(8)
	const view = new DataView(buffer)
	view.setFloat64(0, value, true)
	return [view.getInt32(0, true), view.getInt32(4, true)]
}

/**
 * Builds the `multiplyTranspose*` arguments for a transposed matrix multiply `dX += dY * W` where
 * `input` holds `dY` (`[count, stride]`, active width `rows`) and `output` holds `dX`
 * (`[count, columns]`).
 *
 * @param context - The executor context
 * @param command - The transposed multiply command
 * @returns `[weights, input, output, rows, columns, count, stride]` byte and element arguments
 *
 * @example
 * ```ts
 * buildMultiplyTransposeArguments(context, command)[4] === command.columns // true
 * ```
 */
export function buildMultiplyTransposeArguments(
	context: ExecutorContext | VisionContext,
	command: MultiplyCommand,
): readonly [number, number, number, number, number, number, number] {
	const { weight, format, rows, columns, input, output, stride, count } = command
	const { limit, memory, module } = context
	if (
		![rows, columns, count].every((size) => matchesCount(size, 1)) ||
		![weight, input, output].every((offset) => matchesCount(offset, 0)) ||
		!matchesCount(stride, rows)
	) {
		throw new InferError(
			'A transposed multiply needs positive integer rows, columns, and count, non-negative integer offsets, and an integer stride of at least its rows.',
			{ code: 'ARGUMENT', context: { weight, rows, columns, input, output, stride, count } },
		)
	}
	if (!Object.hasOwn(ACTIVATION_FORMATS, format)) {
		throw new InferError(
			`A transposed multiply reads F32, BF16, Q5_0, Q8_0, Q4_K, or Q6_K weights; ${quoteFaultText(String(format))} is not one.`,
			{ code: 'ARGUMENT', context: { format: String(format) } },
		)
	}
	const { elements, bytes } = GGUF_BLOCKS[format]
	if ((format === 'F32' || format === 'BF16') && module !== undefined && columns % 4 !== 0) {
		throw new InferError(
			`The SIMD transposed kernel writes four columns at a time; ${columns} columns is not a multiple of 4.`,
			{ code: 'ARGUMENT', context: { columns } },
		)
	}
	if (columns % elements !== 0) {
		throw new InferError(
			`A ${format} row holds whole blocks of ${elements} values; ${columns} columns is not a multiple of ${elements}.`,
			{ code: 'ARGUMENT', context: { format, columns } },
		)
	}
	const layout =
		'projector' in context
			? computeVisionLayout(context.projector, limit)
			: computeMemoryLayout(context.architecture, limit, context.offset)
	const length = memory.buffer.byteLength
	if (
		weight + (rows * columns * bytes) / elements > length ||
		4 * (layout.activations + input + (count - 1) * stride + rows) > length ||
		4 * (layout.activations + output + count * columns) > length
	) {
		throw new InferError(
			'A transposed multiply reaches past the memory: the weight matrix, input dY rows, and output dX rows must fit inside the memory.',
			{
				code: 'ARGUMENT',
				context: { weight, format, rows, columns, input, output, stride, count, length },
			},
		)
	}
	return [
		weight,
		4 * (layout.activations + input),
		4 * (layout.activations + output),
		rows,
		columns,
		count,
		stride,
	]
}

/**
 * Runs the TypeScript reference transposed matrix multiply `dX[t, c] += sum_r dY[t, r] * W[r, c]`
 * over columns `[start, end)` for any `WeightFormat`.
 *
 * @param memory - The kernel memory
 * @param format - Storage format of weight matrix `W`
 * @param weights - Byte offset of `W`
 * @param input - Byte offset of `dY`
 * @param output - Byte offset of `dX`
 * @param rows - Number of rows of `W`
 * @param columns - Number of columns of `W`
 * @param count - Number of token rows
 * @param stride - Element stride of `dY`
 * @param start - First column of this share
 * @param end - One past the last column of this share
 *
 * @example
 * ```ts
 * multiplyTransposeRows(memory, 'F32', 0, 64, 128, 4, 4, 1, 4, 0, 4)
 * ```
 */
export function multiplyTransposeRows(
	memory: WebAssembly.Memory,
	format: WeightFormat,
	weights: number,
	input: number,
	output: number,
	rows: number,
	columns: number,
	count: number,
	stride: number,
	start: number,
	end: number,
): void {
	const bytes = new Uint8Array(memory.buffer)
	const floats = new Float32Array(memory.buffer)
	const { elements, bytes: blockBytes } = GGUF_BLOCKS[format]
	const rowBytes = (columns / elements) * blockBytes
	const inputBase = input / 4
	const outputBase = output / 4
	for (let row = 0; row < rows; row += 1) {
		const widened = widenTensor(
			bytes.subarray(weights + row * rowBytes, weights + (row + 1) * rowBytes),
			format,
		)
		for (let tok = 0; tok < count; tok += 1) {
			const dy = floats[inputBase + tok * stride + row] ?? 0
			const dst = outputBase + tok * columns
			for (let col = start; col < end; col += 1) {
				floats[dst + col] = Math.fround(
					(floats[dst + col] ?? 0) + Math.fround(dy * (widened[col] ?? 0)),
				)
			}
		}
	}
}

/**
 * Builds the WASM `normalize` export arguments for a `NormalizeCommand`.
 *
 * @param context - The executor context
 * @param command - The normalization command
 * @returns `[gain, source, target, width, strideBytes, spacingBytes, epsLo, epsHi]`
 *
 * @example
 * ```ts
 * buildNormalizeArguments(context, command)[3] === command.width // true
 * ```
 */
export function buildNormalizeArguments(
	context: ExecutorContext | VisionContext,
	command: NormalizeCommand,
): readonly [number, number, number, number, number, number, number, number] {
	const { gain, source, target, rows, width, epsilon } = command
	const stride = command.stride ?? width
	const spacing = command.spacing ?? width
	const length = context.memory.buffer.byteLength
	if (
		![rows, width].every((size) => matchesCount(size, 1)) ||
		![gain, source, target].every((offset) => matchesCount(offset, 0)) ||
		!matchesCount(stride, width) ||
		!matchesCount(spacing, width) ||
		!isFiniteNumber(epsilon) ||
		epsilon < 0 ||
		gain + 4 * width > length ||
		4 * (source + (rows - 1) * stride + width) > length ||
		4 * (target + (rows - 1) * spacing + width) > length
	) {
		throw new InferError('A normalize command reaches outside memory or carries invalid bounds.', {
			code: 'ARGUMENT',
			context: { gain, source, target, rows, width, stride, spacing, epsilon, length },
		})
	}
	const [epsLo, epsHi] = splitFloat64(epsilon)
	return [gain, 4 * source, 4 * target, width, 4 * stride, 4 * spacing, epsLo, epsHi]
}

/**
 * Builds the WASM `rotate` export arguments for a `RotateCommand`.
 *
 * @param context - The executor context
 * @param command - The rotation command
 * @returns `[baseBytes, strideBytes, heads, headBytes, pairs, interleavedFlag, tableBytes]`
 *
 * @example
 * ```ts
 * buildRotateArguments(context, command)[2] === command.heads // true
 * ```
 */
export function buildRotateArguments(
	context: ExecutorContext | VisionContext,
	command: RotateCommand,
): readonly [number, number, number, number, number, number, number] {
	const { base, stride, heads, head, pairs, interleaved, table, count } = command
	const length = context.memory.buffer.byteLength
	if (
		![heads, head, pairs, count].every((size) => matchesCount(size, 1)) ||
		![base, table].every((offset) => matchesCount(offset, 0)) ||
		!matchesCount(stride, heads * head) ||
		2 * pairs > head ||
		4 * (base + (count - 1) * stride + heads * head) > length ||
		table + 16 * count * pairs > length
	) {
		throw new InferError('A rotate command reaches outside memory or carries invalid bounds.', {
			code: 'ARGUMENT',
			context: { base, stride, heads, head, pairs, table, count, length },
		})
	}
	return [4 * base, 4 * stride, heads, 4 * head, pairs, interleaved ? 1 : 0, table]
}

/**
 * Runs the TypeScript reference in-place rotary turn over work items `[start, end)`.
 *
 * @param memory - The kernel memory
 * @param base - Byte offset of row 0, head 0
 * @param stride - Byte stride between token rows
 * @param heads - Heads per token row
 * @param head - Byte width of one head
 * @param pairs - Rotary pairs per head
 * @param interleaved - `1` for interleaved `(2p, 2p+1)`, `0` for half-split `(p, p + pairs)`
 * @param table - Byte offset of the `f64` `(cos, sin)` pair table
 * @param start - First item
 * @param end - One past the last item
 *
 * @example
 * ```ts
 * rotateRows(memory, 0, 32, 2, 16, 2, 1, 64, 0, 2)
 * ```
 */
export function rotateRows(
	memory: WebAssembly.Memory,
	base: number,
	stride: number,
	heads: number,
	head: number,
	pairs: number,
	interleaved: number,
	table: number,
	start: number,
	end: number,
): void {
	const floats = new Float32Array(memory.buffer)
	const doubles = new Float64Array(memory.buffer)
	const baseEl = base / 4
	const strideEl = stride / 4
	const headEl = head / 4
	const tableEl = table / 8
	for (let item = start; item < end; item += 1) {
		const token = Math.floor(item / heads)
		const h = item - token * heads
		const rowBase = baseEl + token * strideEl + h * headEl
		const tabBase = tableEl + token * pairs * 2
		for (let pair = 0; pair < pairs; pair += 1) {
			const cos = doubles[tabBase + 2 * pair] ?? 1
			const sin = doubles[tabBase + 2 * pair + 1] ?? 0
			const offA = rowBase + (interleaved !== 0 ? 2 * pair : pair)
			const offB = rowBase + (interleaved !== 0 ? 2 * pair + 1 : pair + pairs)
			const a = floats[offA] ?? 0
			const b = floats[offB] ?? 0
			floats[offA] = a * cos - b * sin
			floats[offB] = a * sin + b * cos
		}
	}
}

/**
 * Builds the WASM `unit` export arguments for a `UnitCommand`.
 *
 * @param context - The executor context
 * @param command - The unit normalization command
 * @returns `[baseBytes, strideBytes, rows, width, epsLo, epsHi]`
 *
 * @example
 * ```ts
 * buildUnitArguments(context, command)[3] === command.width // true
 * ```
 */
export function buildUnitArguments(
	context: ExecutorContext | VisionContext,
	command: UnitCommand,
): readonly [number, number, number, number, number, number] {
	const { base, stride, rows, width, epsilon, count } = command
	const length = context.memory.buffer.byteLength
	if (
		![rows, width, count].every((size) => matchesCount(size, 1)) ||
		!matchesCount(base, 0) ||
		!matchesCount(stride, rows * width) ||
		!isFiniteNumber(epsilon) ||
		epsilon < 0 ||
		4 * (base + (count - 1) * stride + rows * width) > length
	) {
		throw new InferError('A unit command reaches outside memory or carries invalid bounds.', {
			code: 'ARGUMENT',
			context: { base, stride, rows, width, epsilon, count, length },
		})
	}
	const [epsLo, epsHi] = splitFloat64(epsilon)
	return [4 * base, 4 * stride, rows, width, epsLo, epsHi]
}

/**
 * Builds the WASM `decay` export arguments for a `DecayCommand`.
 *
 * @param context - The executor context
 * @param command - The decay command
 * @returns `[baseBytes, strideBytes, biasBytes, factorBytes, values]`
 *
 * @example
 * ```ts
 * buildDecayArguments(context, command)[4] === command.values // true
 * ```
 */
export function buildDecayArguments(
	context: ExecutorContext | VisionContext,
	command: DecayCommand,
): readonly [number, number, number, number, number] {
	const { base, stride, bias, factor, values, count } = command
	const length = context.memory.buffer.byteLength
	if (
		![values, count].every((size) => matchesCount(size, 1)) ||
		![base, bias, factor].every((offset) => matchesCount(offset, 0)) ||
		!matchesCount(stride, 2 * values) ||
		4 * (base + (count - 1) * stride + 2 * values) > length ||
		bias + 4 * values > length ||
		factor + 4 * values > length
	) {
		throw new InferError('A decay command reaches outside memory or carries invalid bounds.', {
			code: 'ARGUMENT',
			context: { base, stride, bias, factor, values, count, length },
		})
	}
	return [4 * base, 4 * stride, bias, factor, values]
}

/**
 * Runs the TypeScript reference delta-block beta sigmoid and alpha decay over items `[start, end)`.
 *
 * @param memory - The kernel memory
 * @param strict - If `true`, uses `exponentiate`; otherwise `Math.exp`
 * @param base - Byte offset of token 0's beta values
 * @param stride - Byte stride between token rows
 * @param bias - Byte offset of `ssm_dt.bias`
 * @param factor - Byte offset of `ssm_a`
 * @param values - Number of value heads
 * @param start - First item
 * @param end - One past the last item
 *
 * @example
 * ```ts
 * decayRows(memory, true, 0, 32, 64, 80, 4, 0, 4)
 * ```
 */
export function decayRows(
	memory: WebAssembly.Memory,
	strict: boolean,
	base: number,
	stride: number,
	bias: number,
	factor: number,
	values: number,
	start: number,
	end: number,
): void {
	const floats = new Float32Array(memory.buffer)
	const baseEl = base / 4
	const strideEl = stride / 4
	const biasEl = bias / 4
	const factorEl = factor / 4
	for (let item = start; item < end; item += 1) {
		const token = Math.floor(item / values)
		const head = item - token * values
		const atBeta = baseEl + token * strideEl + head
		const atAlpha = atBeta + values
		floats[atBeta] = computeSigmoid(floats[atBeta] ?? 0, strict)
		floats[atAlpha] = computeDecay(
			floats[atAlpha] ?? 0,
			floats[biasEl + head] ?? 0,
			floats[factorEl + head] ?? 0,
			strict,
		)
	}
}

/**
 * Builds the WASM `add` export arguments for an `AddCommand`.
 *
 * @param context - The executor context
 * @param command - The addition command
 * @returns `[baseBytes, sourceBytes]`
 *
 * @example
 * ```ts
 * buildAddArguments(context, { base: 0, source: 16, length: 16 }) // [0, 64]
 * ```
 */
export function buildAddArguments(
	context: ExecutorContext | VisionContext,
	command: AddCommand,
): readonly [number, number] {
	const { base, source, length: count } = command
	const limit = context.memory.buffer.byteLength
	if (
		!matchesCount(count, 1) ||
		![base, source].every((offset) => matchesCount(offset, 0)) ||
		4 * (base + count) > limit ||
		4 * (source + count) > limit
	) {
		throw new InferError('An add command reaches outside memory or carries invalid bounds.', {
			code: 'ARGUMENT',
			context: { base, source, length: count, limit },
		})
	}
	return [4 * base, 4 * source]
}

/**
 * Runs the TypeScript reference in-place elementwise addition `base[i] += source[i]` over
 * `[start, end)`.
 *
 * @param memory - The kernel memory
 * @param base - Byte offset of the destination float slice
 * @param source - Byte offset of the source float slice
 * @param start - First element index
 * @param end - One past the last element index
 *
 * @example
 * ```ts
 * addRows(memory, 0, 16, 0, 4)
 * ```
 */
export function addRows(
	memory: WebAssembly.Memory,
	base: number,
	source: number,
	start: number,
	end: number,
): void {
	const floats = new Float32Array(memory.buffer)
	const baseEl = base / 4
	const sourceEl = source / 4
	for (let index = start; index < end; index += 1) {
		floats[baseEl + index] = Math.fround(
			(floats[baseEl + index] ?? 0) + (floats[sourceEl + index] ?? 0),
		)
	}
}

/**
 * Builds the `attend` export's arguments for a command, every one but the share, refusing a command
 * outside the context's layers and limit with the `ARGUMENT` code.
 *
 * @remarks
 * It returns the byte addresses of the projection rows, the layer's key rows, its value rows, and
 * the output rows, then `past`, the query heads, the query heads per key-value head, the head
 * width, the projection width, the cache row width, and the width of one output row, `queries *
 * head`. The pass covers `count * architecture.queries` items. A layer whose block is a delta block
 * is refused.
 *
 * @example
 * ```ts
 * buildAttendArguments(context, { layer: 0, count: 2, past: 0 })[4] // 0, the past
 * ```
 */
export function buildAttendArguments(
	context: ExecutorContext,
	command: AttendCommand,
): readonly [
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
] {
	const { layer, count, past } = command
	const { architecture, limit } = context
	const { layers, queries, groups, head } = architecture
	const layout = computeMemoryLayout(architecture, limit, context.offset)
	const cache = layout.blocks[layer]
	if (
		cache?.mixer !== 'attention' ||
		!matchesCount(count, 1) ||
		!matchesCount(past, 0) ||
		past + count > limit
	) {
		throw new InferError(
			`An attention pass needs a layer below ${layers} whose block is an attention block, a positive count, and a past whose sum with the count is at most the limit of ${limit}.`,
			{ code: 'ARGUMENT', context: { layer, count, past, limit } },
		)
	}
	return [
		(layout.activations + layout.projected) * 4,
		cache.keys * 4,
		cache.values * 4,
		(layout.activations + layout.attended) * 4,
		past,
		queries,
		queries / groups,
		head,
		computeProjection(architecture),
		groups * head,
		queries * head,
	]
}

/**
 * Builds the `attend` export's arguments for one patch of a vision pass, every one but the share,
 * refusing a decoder context or a patch outside the encoder's limit with the `ARGUMENT` code.
 *
 * @remarks
 * The patch attends every patch of the image as one token after `patches - 1` cached ones, over one
 * key-value group per head. It returns the byte addresses of the patch's fused row, of the first
 * fused row's keys and values, and of the patch's output row, then `past`, which is `patches - 1`,
 * the heads, a ratio of 1, the head width, the fused row width `3 * dimension` as both the projection
 * and the cache row width, and `dimension` as the width of one output row. The share counts the
 * patch's heads, `projector.heads` items. A command holds at most `merge * merge * limit` patches.
 *
 * @param patch - The patch that attends, below the command's `patches`
 *
 * @example
 * ```ts
 * buildVisionAttendArguments(visionContext, { patches: 16 }, 0)[4] // 15, the past
 * ```
 */
export function buildVisionAttendArguments(
	context: ExecutorContext | VisionContext,
	command: VisionAttendCommand,
	patch: number,
): readonly [
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
] {
	const { patches } = command
	if (!('projector' in context)) {
		throw new InferError(
			"A vision attention pass reads a vision context's fused rows; a decoder context holds none.",
			{ code: 'ARGUMENT', context: { patches, patch } },
		)
	}
	const { projector, limit } = context
	const { dimension, heads, merge } = projector
	if (
		!matchesCount(patches, 1) ||
		patches > merge * merge * limit ||
		!matchesCount(patch, 0) ||
		patch >= patches
	) {
		throw new InferError(
			`A vision attention pass needs from 1 to ${merge * merge * limit} patches and a patch below that count.`,
			{ code: 'ARGUMENT', context: { patches, patch, limit } },
		)
	}
	const { activations, projected, attended } = computeVisionLayout(projector, limit)
	const stride = 3 * dimension
	return [
		4 * (activations + projected + patch * stride),
		4 * (activations + projected + dimension),
		4 * (activations + projected + 2 * dimension),
		4 * (activations + attended + patch * dimension),
		patches - 1,
		heads,
		1,
		dimension / heads,
		stride,
		stride,
		dimension,
	]
}

/**
 * Builds the `attendTile` export's arguments for a run of a vision pass's patches, every one but the
 * share, refusing what `buildVisionAttendArguments` refuses and a run past the command's patches
 * with the `ARGUMENT` code.
 *
 * @remarks
 * The run holds `count` patches from `patch`, each attending every patch of the image, in tiles of
 * `ATTEND_TILE`. It returns `buildVisionAttendArguments`' values for `patch`, with the seventh, the
 * ratio of 1, replaced by `count`, as `TILE_LOCALS` places it. The share counts the run's tiles times
 * `projector.heads` items. A run holds from 1 patch to the last below the command's `patches`.
 *
 * @param patch - The run's first patch
 * @param count - The run's patches
 *
 * @example
 * ```ts
 * buildVisionTileArguments(visionContext, { patches: 20 }, 16, 4)[6] // 4, the run's patches
 * ```
 */
export function buildVisionTileArguments(
	context: ExecutorContext | VisionContext,
	command: VisionAttendCommand,
	patch: number,
	count: number,
): readonly [
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
] {
	const [queries, keys, values, output, past, heads, , head, projection, span, dimension] =
		buildVisionAttendArguments(context, command, patch)
	if (!matchesCount(count, 1) || patch + count > command.patches) {
		throw new InferError(
			`A vision run holds at least 1 patch, the last below the pass's ${command.patches}.`,
			{ code: 'ARGUMENT', context: { patches: command.patches, patch, count } },
		)
	}
	return [queries, keys, values, output, past, heads, count, head, projection, span, dimension]
}

/**
 * Splits a share of a vision pass's items into the runs that cover it: the share's whole patches as
 * one run, and each patch the share covers in part as a run of its own.
 *
 * @remarks
 * An item is a patch times `heads` plus a head. Each run is its first patch, its patches, and the
 * share of each patch's heads it covers, in item order; together the runs cover every item of
 * `[start, end)` once. A run of whole patches covers every head. An empty share has no run.
 *
 * @param heads - The heads of one patch
 * @param start - The share's first item
 * @param end - The item after the share's last
 *
 * @example
 * ```ts
 * computeVisionRuns(2, 3, 8) // [[1, 1, 1, 2], [2, 2, 0, 2]]
 * ```
 */
export function computeVisionRuns(
	heads: number,
	start: number,
	end: number,
): ReadonlyArray<readonly [patch: number, count: number, start: number, end: number]> {
	if (end <= start) return []
	const opening = Math.floor(start / heads)
	const closing = Math.floor(end / heads)
	if (opening === closing) return [[opening, 1, start - opening * heads, end - opening * heads]]
	const whole = Math.ceil(start / heads)
	const before = whole > opening ? [[opening, 1, start - opening * heads, heads] as const] : []
	const runs = closing > whole ? [[whole, closing - whole, 0, heads] as const] : []
	const after = end > closing * heads ? [[closing, 1, 0, end - closing * heads] as const] : []
	return [...before, ...runs, ...after]
}

/**
 * Builds the `gate` export's arguments for a command, every one but the share, refusing a command
 * the memory cannot hold with the `ARGUMENT` code.
 *
 * @remarks
 * It returns the byte addresses of the gate and up rows and of the product rows, both counted from
 * the activations, then `width`. The gate covers `count * width` items.
 *
 * @example
 * ```ts
 * buildGateArguments(context, { input: 0, output: 64, width: 8, count: 2 })[2] // 8, the width
 * ```
 */
export function buildGateArguments(
	context: ExecutorContext,
	command: GateCommand,
): readonly [number, number, number] {
	const { input, output, width, count } = command
	const { architecture, limit, memory } = context
	if (
		![width, count].every((size) => matchesCount(size, 1)) ||
		![input, output].every((offset) => matchesCount(offset, 0))
	) {
		throw new InferError(
			'A gate needs a positive integer width and count, and non-negative integer offsets.',
			{ code: 'ARGUMENT', context: { input, output, width, count } },
		)
	}
	const activations = (context.offset ?? 0) + computeActivationOffset(architecture, limit)
	const length = memory.buffer.byteLength / 4
	if (
		activations + input + 2 * count * width > length ||
		activations + output + count * width > length
	) {
		throw new InferError(
			'A gate reaches past the memory: its gate and up rows and its product rows must end within it.',
			{ code: 'ARGUMENT', context: { input, output, width, count, length } },
		)
	}
	return [(activations + input) * 4, (activations + output) * 4, width]
}

/**
 * Builds a `convolve` command's arguments, every one but the share, refusing a command outside the
 * context's delta blocks, limit, and memory with the `ARGUMENT` code.
 *
 * @remarks
 * It returns the byte addresses of the fused projection rows, of the layer's window, and of its taps,
 * then `count`, the number of channels, and the projection row's width, `computeDeltaProjection`. The
 * convolution covers one item per channel. The layer's block must be a delta block, `count` a
 * positive integer no larger than the limit, and the taps must end within the memory.
 *
 * @example
 * ```ts
 * buildConvolveArguments(context, { layer: 0, weight, count: 2 })[3] // 2, the count
 * ```
 */
export function buildConvolveArguments(
	context: ExecutorContext,
	command: ConvolveCommand,
): readonly [number, number, number, number, number, number] {
	const { layer, weight, count } = command
	const { architecture, limit, memory } = context
	const layout = computeMemoryLayout(architecture, limit, context.offset)
	const cache = layout.blocks[layer]
	const { delta } = architecture
	const channels = delta === undefined ? 0 : computeChannels(delta)
	if (
		cache?.mixer !== 'delta' ||
		delta === undefined ||
		!matchesCount(count, 1) ||
		count > limit ||
		!matchesCount(weight, 0) ||
		weight + 4 * CONVOLUTION_TAPS * channels > memory.buffer.byteLength
	) {
		throw new InferError(
			`A convolution needs a layer below ${architecture.layers} whose block is a delta block, a positive count of at most the limit of ${limit}, and taps that end within the memory.`,
			{ code: 'ARGUMENT', context: { layer, weight, count, limit } },
		)
	}
	return [
		(layout.activations + layout.projected) * 4,
		cache.window * 4,
		weight,
		count,
		channels,
		computeDeltaProjection(delta),
	]
}

/**
 * Builds a `recur` command's arguments, every one but the share, refusing a command outside the
 * context's delta blocks and limit with the `ARGUMENT` code.
 *
 * @remarks
 * It returns the byte addresses of the fused projection rows, of the layer's matrices, and of the
 * output rows, which are the up slots of the gate and up rows, then `count`, the delta blocks' key
 * heads, value heads, and head width, the projection row's width, `computeDeltaProjection`, and the
 * output rows' spacing, twice the value heads' width. The pass covers one item per value head.
 *
 * @example
 * ```ts
 * buildRecurArguments(context, { layer: 0, count: 2 })[3] // 2, the count
 * ```
 */
export function buildRecurArguments(
	context: ExecutorContext,
	command: RecurCommand,
): readonly [number, number, number, number, number, number, number, number, number] {
	const { layer, count } = command
	const { architecture, limit } = context
	const layout = computeMemoryLayout(architecture, limit, context.offset)
	const cache = layout.blocks[layer]
	const { delta } = architecture
	if (cache?.mixer !== 'delta' || delta === undefined || !matchesCount(count, 1) || count > limit) {
		throw new InferError(
			`A delta pass needs a layer below ${architecture.layers} whose block is a delta block, and a positive count of at most the limit of ${limit}.`,
			{ code: 'ARGUMENT', context: { layer, count, limit } },
		)
	}
	const inner = delta.values * delta.head
	return [
		(layout.activations + layout.projected) * 4,
		cache.matrix * 4,
		(layout.activations + layout.gated + inner) * 4,
		count,
		delta.keys,
		delta.values,
		delta.head,
		computeDeltaProjection(delta),
		2 * inner,
	]
}

/**
 * Reads one function export of a kernel instance, refusing a missing one with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * readExport(instance, 'multiply')(...values, 0, rows)
 * ```
 */
export function readExport(instance: WebAssembly.Instance, name: string): AnyFunction {
	const value: unknown = instance.exports[name]
	if (!isFunction(value)) {
		throw new InferError(`The kernel module exports no function named ${JSON.stringify(name)}.`, {
			code: 'ARGUMENT',
			context: { name },
		})
	}
	return value
}

/**
 * Resolves a thread host's size from its option and the host's logical processors, refusing a size
 * that is not a positive integer with the `ARGUMENT` code.
 *
 * @param size - The `ThreadHostOptions.size` option, or undefined for the default
 * @param processors - The host's logical processors; a value that is not a positive integer counts
 * as 1
 * @returns The option when given; otherwise `processors - 1` when `processors` is at least 2, and
 * 1 below that
 *
 * @example
 * ```ts
 * resolveThreadSize(undefined, 16) // 15
 * ```
 */
export function resolveThreadSize(size: number | undefined, processors: number): number {
	if (size === undefined) {
		return matchesCount(processors, 2) ? processors - 1 : 1
	}
	checkCount(size, 'A thread host', 'size')
	return size
}

/**
 * Checks whether a worker's reply reports it ready.
 *
 * @returns True if the reply is a record whose `ready` member is `true`; false otherwise
 *
 * @example
 * ```ts
 * matchesReady({ ready: true }) // true
 * matchesReady({ error: 'LinkError' }) // false
 * ```
 */
export function matchesReady(reply: unknown): boolean {
	return isRecord(reply) && reply['ready'] === true
}

/**
 * Renders the reason a worker's reply gives for failing to start, capped at 500 characters.
 *
 * @example
 * ```ts
 * renderThreadFault({ error: 'LinkError: memory import' }) // 'LinkError: memory import'
 * renderThreadFault(7) // 'an unreadable reply'
 * ```
 */
export function renderThreadFault(reply: unknown): string {
	return isRecord(reply) && typeof reply['error'] === 'string'
		? reply['error'].slice(0, THREAD_FAULT_LIMIT)
		: 'an unreadable reply'
}

/**
 * Resolves a thread host's start bound from its option, refusing a bound that is not a positive
 * integer up to `MAX_TIMEOUT_MS` with the `ARGUMENT` code.
 *
 * @remarks
 * `MAX_TIMEOUT_MS` of `@orkestrel/timeout` is the longest deadline a timer holds, so a host refuses
 * a longer bound here rather than letting the deadline refuse it later with another error class.
 *
 * @param timeout - The `ThreadHostOptions.timeout` option, or undefined for the default
 * @returns The option when given; otherwise `THREAD_TIMEOUT`
 *
 * @example
 * ```ts
 * resolveThreadTimeout(undefined) // 60000
 * resolveThreadTimeout(250) // 250
 * ```
 */
export function resolveThreadTimeout(timeout: number | undefined): number {
	if (timeout === undefined) return THREAD_TIMEOUT
	if (!matchesCount(timeout, 1) || !isTimeoutDuration(timeout)) {
		throw new InferError(
			`A thread host needs a positive integer timeout in milliseconds, at most ${MAX_TIMEOUT_MS}; ${timeout} is not one.`,
			{ code: 'ARGUMENT', context: { timeout } },
		)
	}
	return timeout
}

/**
 * Records that a worker failed after its host started, in the host's status buffer, unless an
 * earlier failure is recorded there.
 *
 * @remarks
 * Claims the record in the `claim` slot of `THREAD_STATUS_SLOTS` and publishes the worker's index
 * plus one in `fault`, so the first failure wins and a later one changes nothing; it records no
 * text. The host's listeners call it for a failure only the calling thread observes; a worker's own
 * bootstrap records through `THREAD_FAULT_RECORDER`, which also writes the raised error's name and
 * message.
 *
 * @param status - The host's status buffer, as `createThreadStatus` creates it
 * @param worker - The index of the worker that failed
 *
 * @example
 * ```ts
 * recordThreadFault(status, 2)
 * Atomics.load(status, THREAD_STATUS_SLOTS.fault) // 3
 * ```
 */
export function recordThreadFault(status: Int32Array, worker: number): void {
	if (Atomics.compareExchange(status, THREAD_STATUS_SLOTS.claim, 0, worker + 1) === 0) {
		Atomics.store(status, THREAD_STATUS_SLOTS.fault, worker + 1)
	}
}

/**
 * Refuses to go on when a host's status buffer records a failed worker, with the `THREAD` code, the
 * worker's index in `context.worker`, and the name and message of the error it raised in
 * `context.name` and `context.message` when the record holds them.
 *
 * @remarks
 * A record that `THREAD_FAULT_RECORDER` wrote for a thrown `Error` holds both texts, one for another
 * thrown value holds the message alone, and one for an exit holds neither. Each text longer than
 * `THREAD_FAULT_LIMIT` code units is cut to that length, ending in `…`, and the refusal's message
 * quotes the error through `quoteFaultText`.
 *
 * @param status - The host's status buffer, as `createThreadStatus` creates it
 *
 * @example
 * ```ts
 * checkThreadFault(status) // throws a InferError with the THREAD code after a worker failed
 * ```
 */
export function checkThreadFault(status: Int32Array): void {
	const fault = Atomics.load(status, THREAD_STATUS_SLOTS.fault)
	if (fault === 0) return
	const span = THREAD_FAULT_LIMIT + 1
	const units = new Uint16Array(
		status.buffer,
		status.byteOffset + THREAD_STATUS_SLOTS.text * Int32Array.BYTES_PER_ELEMENT,
		2 * span,
	)
	const [name, message] = [THREAD_STATUS_SLOTS.name, THREAD_STATUS_SLOTS.message].map(
		(slot, half) => {
			const length = Atomics.load(status, slot)
			return length === 0
				? undefined
				: truncateFaultText(
						String.fromCharCode(...units.subarray(half * span, half * span + length - 1)),
						THREAD_FAULT_LIMIT,
					)
		},
	)
	const worker = fault - 1
	const raised =
		message === undefined
			? ''
			: `, raising ${quoteFaultText(name === undefined ? message : `${name}: ${message}`)}`
	throw new InferError(
		`Worker thread ${worker} failed after it started${raised}; destroy the host and start another.`,
		{
			code: 'THREAD',
			context: {
				worker,
				...(name === undefined ? {} : { name }),
				...(message === undefined ? {} : { message }),
			},
		},
	)
}

/**
 * Returns a promise that rejects with a signal's reason when the signal aborts, and that never
 * settles when its scope aborts first.
 *
 * @remarks
 * The scope removes the signal's listener, so a caller races this promise against its work and
 * aborts the scope when the race ends. A signal that has already aborted when it is called never
 * rejects the promise, so check the signal first.
 *
 * @param signal - The signal whose abort rejects the promise
 * @param scope - The signal whose abort removes the listener
 * @returns A promise that only rejects
 *
 * @example
 * ```ts
 * await Promise.race([work, rejectOnAbort(deadline.signal, scope.signal)])
 * ```
 */
export function rejectOnAbort(signal: AbortSignal, scope: AbortSignal): Promise<never> {
	return new Promise((_, reject) => {
		signal.addEventListener('abort', () => reject(signal.reason), { once: true, signal: scope })
	})
}

/**
 * Describes why a value is not a thread program record, naming each fault it finds.
 *
 * @remarks
 * It reads `source` through its own property descriptor, so no accessor runs and an accessor
 * `source` is named as one, and quotes each
 * unexpected member name with `quoteFaultText`, naming at most eight. A value it cannot inspect, such
 * as a revoked `Proxy` object, is described as unreadable.
 *
 * @param program - The refused value
 * @returns The faults, joined by semicolons
 *
 * @example
 * ```ts
 * describeThreadProgram({ source: '', name: 'fit' }) // 'its source is empty; it carries "name", which a program does not declare'
 * ```
 */
export function describeThreadProgram(program: unknown): string {
	const outcome = attempt(() => {
		if (!isRecord(program)) {
			const kind = isArray(program)
				? 'an array'
				: program === null || program === undefined
					? String(program)
					: typeof program === 'object'
						? 'an object'
						: `a ${typeof program}`
			return [`it is ${kind}, not a plain record`]
		}
		const descriptor = Object.getOwnPropertyDescriptor(program, 'source')
		const source: unknown = descriptor?.value
		const unexpected = Object.keys(program).filter((key) => key !== 'source')
		const named = unexpected.slice(0, 8).map((key) => quoteFaultText(key))
		const fault =
			descriptor === undefined
				? 'missing'
				: !('value' in descriptor)
					? 'an accessor, not a string'
					: isString(source)
						? 'empty'
						: `a ${source === null ? 'null' : typeof source}, not a string`
		return [
			...(isString(source) && source.length > 0 ? [] : [`its source is ${fault}`]),
			...(unexpected.length === 0
				? []
				: [
						`it carries ${named.join(', ')}${unexpected.length > named.length ? ` and ${unexpected.length - named.length} more` : ''}, which a program does not declare`,
					]),
		]
	})
	return outcome.success ? outcome.value.join('; ') : 'it cannot be read as a record'
}

/**
 * Refuses a value that is not a thread program record, with the `ARGUMENT` code.
 *
 * @remarks
 * A thread program is the caller's own code, and a host runs its text with the caller's authority,
 * so a host checks only the record's shape here and never reads untrusted text as a program. The
 * message names each fault `describeThreadProgram` finds.
 *
 * @param program - The value a host's `start` received as its program
 *
 * @example
 * ```ts
 * checkThreadProgram({ source: 7 }) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkThreadProgram(program: unknown): void {
	if (isThreadProgram(program)) return
	throw new InferError(
		`A thread program is a plain record with one member, source: the non-empty text of a script that declares serveThread(setup, post). This one fails: ${describeThreadProgram(program)}.`,
		{ code: 'ARGUMENT' },
	)
}

/**
 * Refuses a page that cannot share a memory with Web Workers, with the `HOST` code and the reading
 * in `context.isolated`.
 *
 * @remarks
 * A browser host passes whether the page is `crossOriginIsolated` and holds `SharedArrayBuffer`; the
 * helper reads no host object itself.
 *
 * @param isolated - If `true`, the page can share a memory and the call returns; if `false`, it throws
 *
 * @example
 * ```ts
 * checkIsolation(true) // returns
 * checkIsolation(false) // throws a InferError with the HOST code
 * ```
 */
export function checkIsolation(isolated: boolean): void {
	if (isolated) return
	throw new InferError(
		'Web Workers can share a memory only on a crossOriginIsolated page: serve the document with Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp.',
		{ code: 'HOST', context: { isolated } },
	)
}

/**
 * Wraps a failure of a thread host's start in an infer error: `ABORT` when the caller aborted, and
 * `THREAD` otherwise, naming the start bound when it passed.
 *
 * @remarks
 * A signal that has aborted by the time the failure is wrapped outranks every failure, an infer error
 * included, so an aborted start rejects with `ABORT` and the caller's reason as its cause, even when
 * that reason is itself an infer error the start's race rejected with. Otherwise an infer error passes
 * through unchanged, and any other failure becomes the error's cause. The caller's abort outranks the
 * start bound.
 *
 * @param error - The failure the start caught
 * @param signal - The caller's signal, or undefined when the start could not be cancelled
 * @param timeout - The start bound in milliseconds when it passed; undefined otherwise
 *
 * @example
 * ```ts
 * wrapThreadError(new Error('exit 1'), undefined).code // 'THREAD'
 * wrapThreadError(new Error('timed out'), undefined, 250).context // { timeout: 250 }
 * ```
 */
export function wrapThreadError(
	error: unknown,
	signal: AbortSignal | undefined,
	timeout?: number,
): InferError {
	if (signal?.aborted === true) {
		return new InferError('The thread start was aborted.', { code: 'ABORT', cause: signal.reason })
	}
	if (isInferError(error)) return error
	if (timeout !== undefined) {
		return new InferError(
			`Not every worker thread reported ready within the start bound of ${timeout} ms.`,
			{ code: 'THREAD', context: { timeout }, cause: error },
		)
	}
	return new InferError('A worker thread failed to start.', { code: 'THREAD', cause: error })
}

/**
 * Builds the first message a thread host posts one worker: the setup with the worker's index and the
 * host's size added, and the host's status buffer.
 *
 * @param setup - The setup the host's start received
 * @param worker - The worker's index
 * @param size - The host's size
 * @param status - The host's status buffer, as `createThreadStatus` creates it
 * @returns The message
 *
 * @example
 * ```ts
 * buildThreadMessage({ control }, 1, 2, status).setup // { control, index: 1, size: 2 }
 * ```
 */
export function buildThreadMessage(
	setup: ThreadSetup,
	worker: number,
	size: number,
	status: Int32Array<SharedArrayBuffer>,
): ThreadMessage {
	return { setup: { ...setup, index: worker, size }, status: status.buffer }
}

/**
 * Refuses a worker's first reply when it does not report the worker ready, with the `THREAD` code,
 * the worker's index in `context.worker`, and the reason the reply gives.
 *
 * @remarks
 * A reply passes as `matchesReady` reads it, and the message renders its reason through
 * `renderThreadFault`.
 *
 * @param reply - The worker's first reply
 * @param worker - The worker's index
 *
 * @example
 * ```ts
 * checkThreadReply({ error: 'LinkError: memory import' }, 2) // throws a InferError with the THREAD code
 * ```
 */
export function checkThreadReply(reply: unknown, worker: number): void {
	if (matchesReady(reply)) return
	throw new InferError(`Worker thread ${worker} failed to start: ${renderThreadFault(reply)}`, {
		code: 'THREAD',
		context: { worker },
	})
}

/**
 * Races a thread host's start against its deadline and the caller's signal, and on a failure stops
 * the workers and rejects with the failure `wrapThreadError` makes.
 *
 * @remarks
 * It arms the deadline, then races `ready` against the deadline's signal and the caller's. On a
 * failure it wraps the failure first, naming the deadline's `ms` when the deadline expired, then runs
 * and awaits `stop`, then rejects. Either way it clears the deadline and aborts the scope it passed
 * to `ready`, which removes every listener the race added.
 *
 * @param ready - Waits on every worker's ready reply, listening until the scope aborts
 * @param stop - Terminates every worker the start created
 * @param deadline - The start's unarmed deadline, as `createThreadDeadline` creates it
 * @param signal - The caller's signal, or undefined when the start cannot be cancelled
 *
 * @example
 * ```ts
 * await raceThreadStart(
 * 	(scope) => Promise.all(workers.map((worker) => once(worker, 'message', { signal: scope }))),
 * 	() => Promise.allSettled(workers.map((worker) => worker.terminate())),
 * 	createThreadDeadline(60_000, signal),
 * 	signal,
 * )
 * ```
 */
export async function raceThreadStart(
	ready: (scope: AbortSignal) => Promise<unknown>,
	stop: () => unknown,
	deadline: TimeoutInterface,
	signal: AbortSignal | undefined,
): Promise<void> {
	const scope = new AbortController()
	deadline.start()
	try {
		await Promise.race([
			ready(scope.signal),
			rejectOnAbort(deadline.signal, scope.signal),
			...(signal === undefined ? [] : [rejectOnAbort(signal, scope.signal)]),
		])
	} catch (error) {
		const failure = wrapThreadError(error, signal, deadline.expired ? deadline.ms : undefined)
		await stop()
		throw failure
	} finally {
		deadline.clear()
		scope.abort()
	}
}

/**
 * Computes where every region of the kernel memory that a decoder shape and a state limit fix
 * sits: the cache, the activations, the quantized activations, and where the weights begin.
 *
 * @remarks
 * The blocks' caches sit from element 0, one after another in layer order, as `computeBlockOffset`
 * places them. The activations sit where `computeActivationOffset` places them, their rows in the
 * order `MemoryLayout` names, `limit` rows each, then the one logits row of `vocabulary` elements and
 * the gate rows of a family whose `gated` is `true`. The quantized region follows, `4 * limit *
 * widest` bytes, `widest` the largest of `dimension`, `queries * head`, and `width`, and the weights
 * begin after it. Each region starts on a `MEMORY_ALIGNMENT` boundary. `computeWeightLayout` places
 * the weights from `weights`.
 *
 * @param architecture - The decoder's shape
 * @param limit - The most state tokens one forward admits
 * @returns The layout
 *
 * @example
 * ```ts
 * computeMemoryLayout(architecture, 128).blocks[0] // { mixer: 'attention', keys: 0, values: 24576 }, for SmolLM2-135M's shape
 * ```
 */
export function computeMemoryLayout(
	architecture: Architecture,
	limit: number,
	offset = 0,
): MemoryLayout {
	const { family, dimension, queries, groups, head, width, vocabulary, delta } = architecture
	const window = delta === undefined ? 0 : (delta.taps - 1) * computeChannels(delta)
	const activations = offset + computeActivationOffset(architecture, limit)
	const attended = limit * computeProjectedWidth(architecture)
	const residual = attended + limit * queries * head
	const normed = residual + limit * dimension
	const gated = normed + limit * dimension
	const product = gated + 2 * limit * width
	const logits = product + limit * width
	const gates = logits + vocabulary
	const end = gates + (ARCHITECTURE_FAMILIES[family].gated ? limit * queries * head : 0)
	const quantized = alignOffset(activations + end, MEMORY_ALIGNMENT)
	const widest = Math.max(dimension, queries * head, width)
	return {
		cache: offset + computeCacheOffset(architecture),
		blocks: computeMixers(architecture).map((mixer, layer): BlockCache => {
			const blockOffset = offset + computeBlockOffset(architecture, limit, layer)
			return mixer === 'attention'
				? { mixer, keys: blockOffset, values: blockOffset + limit * groups * head }
				: { mixer, window: blockOffset, matrix: blockOffset + window }
		}),
		activations,
		projected: 0,
		attended,
		residual,
		normed,
		gated,
		product,
		logits,
		gates,
		quantized: 4 * quantized,
		weights: 4 * alignOffset(quantized + limit * widest, MEMORY_ALIGNMENT),
	}
}

/**
 * Computes the number of 32-bit elements of the kernel memory before its weights, for a decoder
 * shape and a state limit, without laying out any block.
 *
 * @remarks
 * Equals a quarter of the `weights` byte of `computeMemoryLayout` for the same arguments: the cache,
 * the activations, and the quantized region. The weights follow, as many bytes as
 * `computeWeightLayout` counts for the base's tensor formats, so a memory holds at least this many
 * elements, and a shape whose count passes one WebAssembly memory is refused before anything is
 * read.
 *
 * @param architecture - The decoder's shape
 * @param limit - The most state tokens one forward admits
 * @returns The element count
 *
 * @example
 * ```ts
 * 4 * computeMemoryLength(architecture, 128) === computeMemoryLayout(architecture, 128).weights // true
 * ```
 */
export function computeMemoryLength(architecture: Architecture, limit: number): number {
	const { family, dimension, queries, head, width, vocabulary } = architecture
	const attended = queries * head
	const quantized = alignOffset(
		computeActivationOffset(architecture, limit) +
			limit * computeProjectedWidth(architecture) +
			(ARCHITECTURE_FAMILIES[family].gated ? 2 : 1) * limit * attended +
			2 * limit * dimension +
			3 * limit * width +
			vocabulary,
		MEMORY_ALIGNMENT,
	)
	const widest = Math.max(dimension, attended, width)
	return alignOffset(quantized + limit * widest, MEMORY_ALIGNMENT)
}

/**
 * Computes where every weight of a base sits in the kernel memory, from the byte where the memory
 * layout begins the weights, keeping each matrix in its file's format.
 *
 * @remarks
 * A two-dimensional tensor keeps its format, except `F16`, which widens to `F32`; a
 * one-dimensional tensor widens to `F32`. The order is the embedding, then each block's tensors as
 * `BLOCK_TENSORS` orders them for the family and the block's mixer, then the final gain. Consecutive
 * tensors of one fused matrix that keep one format share a run, and each run, matrix, gain, and
 * vector starts on a 64-byte boundary. Thrown with the `FORMAT` code when the tensors lack one the
 * forward reads, hold one of other extents than `computeTensorDimensions` gives, or hold a
 * convolution's taps in another format than `F32`.
 *
 * @param architecture - The decoder's shape
 * @param limit - The most state tokens one forward admits
 * @param tensors - The base file's tensor records
 * @returns The layout; its `length` is the memory's bytes
 *
 * @example
 * ```ts
 * computeWeightLayout(architecture, 128, header.tensors).embedding.format // 'Q8_0', for a q8_0 file
 * ```
 */
export function computeWeightLayout(
	architecture: Architecture,
	limit: number,
	tensors: readonly GGUFTensor[],
): WeightLayout {
	const named = new Map(tensors.map((tensor) => [tensor.name, tensor]))
	const mixers = computeMixers(architecture)
	const untied = named.has('output.weight')
	const placements: ReadonlyArray<readonly [name: string, suffix: string, fused: string]> = [
		['token_embd.weight', 'token_embd.weight', 'embedding'],
		...mixers.flatMap((mixer, layer) =>
			Object.entries(BLOCK_TENSORS[architecture.family][mixer]).map(
				([suffix, member]): readonly [string, string, string] => [
					`blk.${layer}.${suffix}`,
					suffix,
					`${layer}:${member}`,
				],
			),
		),
		['output_norm.weight', 'output_norm.weight', 'norm'],
		...(untied ? [['output.weight', 'output.weight', 'output'] as const] : []),
	]
	const entries = placements.map(([name, suffix, fused]) => {
		const tensor = named.get(name)
		if (tensor === undefined) {
			throw new InferError(`The file lacks the tensor ${quoteFaultText(name)}.`, {
				code: 'FORMAT',
				context: { name },
			})
		}
		const dimensions = computeTensorDimensions(suffix, architecture)
		if (!matchesElements(tensor.dimensions, dimensions)) {
			throw new InferError(
				`The tensor ${quoteFaultText(name)} has extents [${tensor.dimensions.join(', ')}]; the runtime reads [${dimensions.join(', ')}].`,
				{ code: 'FORMAT', context: { name, dimensions: tensor.dimensions, expected: dimensions } },
			)
		}
		if (suffix === 'ssm_conv1d.weight' && tensor.format !== 'F32') {
			throw new InferError(
				`The tensor ${quoteFaultText(name)} is stored as ${tensor.format}; the runtime reads a convolution's taps as F32.`,
				{ code: 'FORMAT', context: { name, format: tensor.format } },
			)
		}
		const columns = dimensions[0] ?? 1
		const rows = dimensions[1] ?? 1
		const format: WeightFormat =
			dimensions.length === 1 || tensor.format === 'F16' ? 'F32' : tensor.format
		return { fused, format, rows, columns }
	})
	const starts = entries.flatMap((entry, index) =>
		index === 0 ||
		entries[index - 1]?.fused !== entry.fused ||
		entries[index - 1]?.format !== entry.format
			? [index]
			: [],
	)
	const runs = starts.map((start, index) => {
		const members = entries.slice(start, starts[index + 1] ?? entries.length)
		const first = members[0] ?? { fused: '', format: 'F32' as const, rows: 0, columns: 0 }
		const rows = members.reduce((sum, member) => sum + member.rows, 0)
		const { elements, bytes } = GGUF_BLOCKS[first.format]
		return {
			fused: first.fused,
			format: first.format,
			rows,
			size: (rows * first.columns * bytes) / elements,
		}
	})
	const offsets = new Float64Array(runs.length)
	let next = computeMemoryLayout(architecture, limit).weights
	for (let index = 0; index < runs.length; index += 1) {
		offsets[index] = next
		next = alignOffset(next + (runs[index]?.size ?? 0), 4 * MEMORY_ALIGNMENT)
	}
	const matrices = new Map(
		runs.map((current) => [
			current.fused,
			runs.flatMap((run, position): MatrixLayout[] =>
				run.fused === current.fused
					? [{ offset: offsets[position] ?? 0, format: run.format, rows: run.rows }]
					: [],
			),
		]),
	)
	const empty: MatrixLayout = { offset: 0, format: 'F32', rows: 0 }
	const output = matrices.get('output')?.[0]
	return {
		embedding: matrices.get('embedding')?.[0] ?? empty,
		...(output === undefined ? {} : { output }),
		blocks: mixers.map((mixer, layer): BlockLayout => {
			const shared = {
				projection: matrices.get(`${layer}:projection`) ?? [],
				output: matrices.get(`${layer}:output`)?.[0] ?? empty,
				feedforward: matrices.get(`${layer}:feedforward`)?.[0]?.offset ?? 0,
				gate: matrices.get(`${layer}:gate`) ?? [],
				down: matrices.get(`${layer}:down`)?.[0] ?? empty,
			}
			const query = matrices.get(`${layer}:query`)?.[0]?.offset
			const key = matrices.get(`${layer}:key`)?.[0]?.offset
			return mixer === 'attention'
				? {
						mixer,
						attention: matrices.get(`${layer}:attention`)?.[0]?.offset ?? 0,
						...shared,
						...(query === undefined ? {} : { query }),
						...(key === undefined ? {} : { key }),
					}
				: {
						mixer,
						delta: matrices.get(`${layer}:delta`)?.[0]?.offset ?? 0,
						taps: matrices.get(`${layer}:taps`)?.[0]?.offset ?? 0,
						bias: matrices.get(`${layer}:bias`)?.[0]?.offset ?? 0,
						decay: matrices.get(`${layer}:decay`)?.[0]?.offset ?? 0,
						norm: matrices.get(`${layer}:norm`)?.[0]?.offset ?? 0,
						...shared,
					}
		}),
		norm: matrices.get('norm')?.[0]?.offset ?? 0,
		length: next,
	}
}

/**
 * Computes the rotary position table: the cosine and the sine of each position's angle for each
 * pair of a head's rotary elements.
 *
 * @remarks
 * Pair `j` of a rotary width of `rotary` turns by `position / theta ** (2j / rotary)` radians, in
 * double precision. Element `2 * (position * rotary / 2 + j)` holds the cosine and the next element
 * the sine. Which elements of a head make a pair is the family's `interleaved`.
 *
 * @param architecture - The decoder's shape
 * @param limit - The number of positions
 * @returns A fresh table of `limit * rotary` values
 *
 * @example
 * ```ts
 * computeRotaryTable(architecture, 128)[0] // 1, the cosine at position 0
 * ```
 */
export function computeRotaryTable(
	architecture: Architecture,
	limit: number,
): Float64Array<ArrayBuffer> {
	const { theta, rotary } = architecture
	const half = rotary / 2
	return Float64Array.from({ length: limit * rotary }, (_, slot) => {
		const index = Math.floor(slot / 2)
		const position = Math.floor(index / half)
		const pair = index - position * half
		const angle = position / Math.pow(theta, (2 * pair) / rotary)
		return slot % 2 === 0 ? Math.cos(angle) : Math.sin(angle)
	})
}

/**
 * Reads one named tensor of a GGUF file held in memory, refusing a missing tensor or one of other
 * extents with the `FORMAT` code.
 *
 * @param bytes - The whole file
 * @param header - The file's header
 * @param name - The tensor's name
 * @param dimensions - The extents the reader expects, innermost first
 * @returns A fresh array of the tensor's values, widened to 32-bit floats
 *
 * @example
 * ```ts
 * readNamedTensor(bytes, header, 'output_norm.weight', [576]).length // 576
 * ```
 */
export function readNamedTensor(
	bytes: Uint8Array,
	header: GGUFHeader,
	name: string,
	dimensions: readonly number[],
): Float32Array<ArrayBuffer> {
	const tensor = header.tensors.find((entry) => entry.name === name)
	if (tensor === undefined) {
		throw new InferError(`The file lacks the tensor ${quoteFaultText(name)}.`, {
			code: 'FORMAT',
			context: { name },
		})
	}
	if (!matchesElements(tensor.dimensions, dimensions)) {
		throw new InferError(
			`The tensor ${quoteFaultText(name)} has extents [${tensor.dimensions.join(', ')}]; the runtime reads [${dimensions.join(', ')}].`,
			{ code: 'FORMAT', context: { name, dimensions: tensor.dimensions, expected: dimensions } },
		)
	}
	const start = header.offset + tensor.offset
	return widenTensor(bytes.subarray(start, start + computeTensorBytes(tensor)), tensor.format)
}

/**
 * Collects the runs of one block's layout that hold each of its members' tensors, by member.
 *
 * @remarks
 * The members are those `BLOCK_TENSORS` names. A gain and a vector, which the layout holds as a byte
 * offset alone, are one `F32` run.
 *
 * @param block - The block's layout
 * @returns Each member's runs
 *
 * @example
 * ```ts
 * collectBlockRuns(block).get('gate') === block.gate // true
 * ```
 */
export function collectBlockRuns(block: BlockLayout): ReadonlyMap<string, readonly MatrixLayout[]> {
	const vectors: ReadonlyArray<readonly [member: string, offset: number | undefined]> =
		block.mixer === 'attention'
			? [
					['attention', block.attention],
					['query', block.query],
					['key', block.key],
					['feedforward', block.feedforward],
				]
			: [
					['delta', block.delta],
					['taps', block.taps],
					['bias', block.bias],
					['decay', block.decay],
					['norm', block.norm],
					['feedforward', block.feedforward],
				]
	return new Map<string, readonly MatrixLayout[]>([
		...vectors.flatMap(([member, offset]): ReadonlyArray<readonly [string, MatrixLayout[]]> =>
			offset === undefined ? [] : [[member, [{ offset, format: 'F32', rows: 1 }]]],
		),
		['projection', block.projection],
		['output', [block.output]],
		['gate', block.gate],
		['down', [block.down]],
	])
}

/**
 * Writes a base file's weights into the kernel memory where a weight layout places them, each matrix
 * in the format the layout names.
 *
 * @remarks
 * The tensors `BLOCK_TENSORS` gives one member of a block for the file's family and the block's mixer
 * go into that member's fused runs, in the table's order. A tensor whose run keeps its file format
 * is copied as its stored bytes, unrepacked, a `BF16` matrix included; an `F16` tensor, and every
 * one-dimensional tensor, is widened to 32-bit floats. An untied output projection is not read. The layout must come
 * from `computeWeightLayout` over the same header, which refuses a missing tensor and one of other
 * extents; a tensor the layout places and the header lacks is refused with the `FORMAT` code, and so
 * is a copied block whose scale is infinite or NaN, as `readBlockScale` reads it.
 *
 * @param memory - The kernel memory, at least `weights.length` bytes long
 * @param bytes - The whole base file
 * @param header - The file's header
 * @param weights - Where the weights go
 *
 * @example
 * ```ts
 * writeWeights(memory, bytes, header, computeWeightLayout(architecture, 128, header.tensors))
 * ```
 */
export function writeWeights(
	memory: WebAssembly.Memory,
	bytes: Uint8Array,
	header: GGUFHeader,
	weights: WeightLayout,
): void {
	const target = new Uint8Array(memory.buffer)
	const named = new Map(header.tensors.map((tensor) => [tensor.name, tensor]))
	const tables = BLOCK_TENSORS[readFamily(header.metadata)]
	const groups: ReadonlyArray<readonly [names: readonly string[], runs: readonly MatrixLayout[]]> =
		[
			[['token_embd.weight'], [weights.embedding]],
			...weights.blocks.flatMap((block, layer) => {
				const entries = Object.entries(tables[block.mixer])
				return Array.from(
					collectBlockRuns(block),
					([member, runs]): readonly [readonly string[], readonly MatrixLayout[]] => [
						entries
							.filter(([, holder]) => holder === member)
							.map(([suffix]) => `blk.${layer}.${suffix}`),
						runs,
					],
				)
			}),
			[['output_norm.weight'], [{ offset: weights.norm, format: 'F32', rows: 1 }]],
			...(weights.output === undefined ? [] : [[['output.weight'], [weights.output]] as const]),
		]
	for (const [names, runs] of groups) {
		const members = names.map((name) => {
			const tensor = named.get(name)
			if (tensor === undefined) {
				throw new InferError(`The file lacks the tensor ${quoteFaultText(name)}.`, {
					code: 'FORMAT',
					context: { name },
				})
			}
			return tensor
		})
		const columns = members[0]?.dimensions[0] ?? 1
		for (const [index, tensor] of members.entries()) {
			const row = members
				.slice(0, index)
				.reduce((sum, member) => sum + (member.dimensions[1] ?? 1), 0)
			const first = runs
				.map((_, position) => runs.slice(0, position).reduce((sum, prior) => sum + prior.rows, 0))
				.findLastIndex((start) => start <= row)
			const run = runs[first] ?? weights.embedding
			const start = runs.slice(0, first).reduce((sum, prior) => sum + prior.rows, 0)
			const { elements, bytes: size } = GGUF_BLOCKS[run.format]
			const offset = run.offset + ((row - start) * columns * size) / elements
			const source = bytes.subarray(
				header.offset + tensor.offset,
				header.offset + tensor.offset + computeTensorBytes(tensor),
			)
			// A block copied as stored is never decoded, so each block scale is read for its refusal here.
			const scales =
				run.format !== tensor.format
					? []
					: tensor.format === 'Q4_K'
						? [0, 2]
						: tensor.format === 'Q6_K'
							? [208]
							: tensor.format === 'Q8_0' || tensor.format === 'Q5_0'
								? [0]
								: []
			const view = new DataView(source.buffer, source.byteOffset, source.byteLength)
			for (let block = 0; scales.length > 0 && block < source.length / size; block += 1) {
				for (const at of scales) readBlockScale(view, block * size + at, tensor.format)
			}
			target.set(
				run.format === tensor.format
					? source
					: new Uint8Array(widenTensor(source, tensor.format).buffer),
				offset,
			)
		}
	}
}

/**
 * Reads one token's row of the embedding matrix from the kernel memory, decoded to 32-bit floats.
 *
 * @remarks
 * The row takes `columns / GGUF_BLOCKS[format].elements` blocks from the matrix's byte offset plus
 * the token times the row's bytes, and `widenTensor` decodes them as the file's format reads. The
 * calling thread reads a row this way for each token a forward embeds, so the matrix stays in its
 * file's format.
 *
 * @param memory - The kernel memory
 * @param matrix - The embedding matrix, as `WeightLayout.embedding` locates it
 * @param columns - The row's values, the embedding width
 * @param token - The token id, below `matrix.rows`
 * @returns A fresh array of `columns` values
 *
 * @example
 * ```ts
 * readEmbeddingRow(memory, weights.embedding, architecture.dimension, 42).length // the dimension
 * ```
 */
export function readEmbeddingRow(
	memory: WebAssembly.Memory,
	matrix: MatrixLayout,
	columns: number,
	token: number,
): Float32Array<ArrayBuffer> {
	const { elements, bytes } = GGUF_BLOCKS[matrix.format]
	const size = (columns / elements) * bytes
	const start = matrix.offset + token * size
	return widenTensor(new Uint8Array(memory.buffer, start, size), matrix.format)
}

/**
 * Checks whether a value falls outside a vocabulary: no safe integer, below 0, or at least the
 * vocabulary's size.
 *
 * @param token - The value a forward or a sampler reads as a token id
 * @param vocabulary - The vocabulary's size, in tokens
 * @returns True if the value is no id of the vocabulary; false otherwise
 *
 * @example
 * ```ts
 * matchesOutOfVocabulary(49151, 49152) // false
 * matchesOutOfVocabulary(49152, 49152) // true
 * ```
 */
export function matchesOutOfVocabulary(token: number, vocabulary: number): boolean {
	return !Number.isSafeInteger(token) || token < 0 || token >= vocabulary
}

/**
 * Refuses a forward the backbone cannot run, with the `ARGUMENT` code.
 *
 * @remarks
 * A forward reads a sequence that fills 1 to `limit` cache rows, as `countSequenceRows` counts them,
 * and ends with a token id. Each token id is a safe integer from 0 to below
 * `architecture.vocabulary`. Each image's grid holds a positive whole number of columns and rows,
 * its values hold one `architecture.dimension`-wide row per token of the grid, and the architecture
 * holds the `sections` its rows turn by. The depth is an integer from 1 to `architecture.layers`. A
 * `predict` checks its sequence at the depth `architecture.layers`, because it runs every block.
 *
 * @param sequence - The forward's token ids and image embeddings
 * @param depth - The number of decoder blocks to run
 * @param architecture - The decoder's shape
 * @param limit - The most cache rows one forward admits
 *
 * @example
 * ```ts
 * checkForward([1, 2], 31, smollm, 128) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkForward(
	sequence: readonly SequenceEntry[],
	depth: number,
	architecture: Architecture,
	limit: number,
): void {
	const { dimension, vocabulary, sections } = architecture
	const image = sequence.findIndex(
		(entry) => typeof entry !== 'number' && !matchesSequenceImage(entry, dimension),
	)
	if (image >= 0) {
		throw new InferError(
			`Entry ${image} of the forward is an image whose grid holds no positive whole columns and rows, or whose values hold no ${dimension}-wide row per token of the grid.`,
			{ code: 'ARGUMENT', context: { index: image } },
		)
	}
	const rows = countSequenceRows(sequence)
	if (sequence.length === 0 || rows > limit) {
		throw new InferError(`A forward reads 1 to ${limit} tokens; this one holds ${rows}.`, {
			code: 'ARGUMENT',
			context: { tokens: rows, limit },
		})
	}
	const outside = sequence.findIndex(
		(entry) => typeof entry === 'number' && matchesOutOfVocabulary(entry, vocabulary),
	)
	if (outside >= 0) {
		throw new InferError(
			`Token ${outside} of the forward is no id of the ${vocabulary}-token vocabulary.`,
			{ code: 'ARGUMENT', context: { index: outside } },
		)
	}
	const placed = sequence.findIndex((entry) => typeof entry !== 'number')
	if (placed >= 0 && sections === undefined) {
		throw new InferError(
			`Entry ${placed} of the forward is an image, and the ${architecture.family} base holds no rope.dimension_sections to turn its rows by.`,
			{ code: 'ARGUMENT', context: { index: placed } },
		)
	}
	if (typeof sequence.at(-1) !== 'number') {
		throw new InferError('A forward ends with a token id; this one ends with an image.', {
			code: 'ARGUMENT',
			context: { index: sequence.length - 1 },
		})
	}
	if (!matchesCount(depth, 1) || depth > architecture.layers) {
		throw new InferError(
			`A depth runs 1 to ${architecture.layers} decoder blocks; ${depth} is not one of them.`,
			{ code: 'ARGUMENT', context: { depth, layers: architecture.layers } },
		)
	}
}

/**
 * Checks whether an image embedding is one a forward reads: a grid of positive whole columns and
 * rows, and one `dimension`-wide row of values per token of the grid.
 *
 * @param image - The image embedding
 * @param dimension - The text model's width
 * @returns True if a forward reads the embedding; false otherwise
 *
 * @example
 * ```ts
 * matchesSequenceImage({ grid, values: new Float32Array(4 * 32), digest }, 32) // true, for a 2 × 2 grid
 * ```
 */
export function matchesSequenceImage(image: ImageEmbedding, dimension: number): boolean {
	const { columns, rows } = image.grid
	return (
		matchesCount(columns, 1) &&
		matchesCount(rows, 1) &&
		image.values.length === columns * rows * dimension
	)
}

/**
 * Computes the number of cache rows a sequence fills: one per token id, and one per token of each
 * image's grid.
 *
 * @param sequence - The token ids and image embeddings
 * @returns The number of rows
 *
 * @example
 * ```ts
 * countSequenceRows([start, embedding, end]) // 2 + embedding.grid.columns * embedding.grid.rows
 * ```
 */
export function countSequenceRows(sequence: readonly SequenceEntry[]): number {
	return sequence.reduce<number>(
		(rows, entry) => rows + (typeof entry === 'number' ? 1 : entry.grid.columns * entry.grid.rows),
		0,
	)
}

/**
 * Checks whether two sequence entries are the same: two equal token ids, or two images of one grid
 * whose rows' digests are equal.
 *
 * @param one - One entry
 * @param two - The other entry, or undefined past the other sequence's end
 * @returns True if the entries are the same; false otherwise
 *
 * @example
 * ```ts
 * matchesSequenceEntry(198, 198) // true
 * matchesSequenceEntry(embedding, { ...embedding, grid: { ...embedding.grid, columns: 1 } }) // false
 * ```
 */
export function matchesSequenceEntry(one: SequenceEntry, two: SequenceEntry | undefined): boolean {
	if (typeof one === 'number' || typeof two === 'number' || two === undefined) return one === two
	return (
		one.digest === two.digest &&
		one.grid.columns === two.grid.columns &&
		one.grid.rows === two.grid.rows
	)
}

/**
 * Computes the number of leading entries two sequences share.
 *
 * @remarks
 * Token ids match by value and images as `matchesSequenceEntry` states, by their rows' digest and
 * their grid. A backbone of attention blocks alone reads it against the list its cache holds: a
 * `predict` reuses that many cached entries, short of its last token, and an `embed` keeps that many.
 * A backbone with delta blocks reads it to test whether a sequence extends the cached list, and how
 * far a round's rows still hold.
 *
 * @param one - One sequence
 * @param two - The other sequence
 * @returns The length of their longest common prefix, from 0 to the shorter sequence's length
 *
 * @example
 * ```ts
 * computeSharedPrefix([1, 4093, 198, 504], [1, 4093, 32]) // 2
 * ```
 */
export function computeSharedPrefix(
	one: readonly SequenceEntry[],
	two: readonly SequenceEntry[],
): number {
	const index = one.findIndex((entry, position) => !matchesSequenceEntry(entry, two[position]))
	return index < 0 ? Math.min(one.length, two.length) : index
}

/**
 * Computes each cache row's rotary position for a sequence, as llama.cpp's `mtmd` places them.
 *
 * @remarks
 * A token id at position `p` takes `[p, p, p]`, and the next entry starts at `p + 1`. Image token `i`
 * of a grid `columns` wide, starting at `p`, takes `[p, p + Math.floor(i / columns), p + (i %
 * columns)]`, and the next entry starts at `p` plus the larger of the grid's columns and rows.
 *
 * @param sequence - The token ids and image embeddings
 * @returns One position per cache row, in row order
 *
 * @example
 * ```ts
 * computeRotaryPositions([7, embedding, 9]) // [[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2], [3, 3, 3]], for a 2 × 2 grid
 * ```
 */
export function computeRotaryPositions(
	sequence: readonly SequenceEntry[],
): readonly RotaryPosition[] {
	const starts = new Float64Array(sequence.length)
	let next = 0
	for (let index = 0; index < sequence.length; index += 1) {
		starts[index] = next
		const entry = sequence[index]
		next +=
			entry === undefined || typeof entry === 'number'
				? 1
				: Math.max(entry.grid.columns, entry.grid.rows)
	}
	return sequence.flatMap((entry, index): RotaryPosition[] => {
		const start = starts[index] ?? 0
		if (typeof entry === 'number') return [[start, start, start]]
		const { columns, rows } = entry.grid
		return Array.from({ length: columns * rows }, (_, token): RotaryPosition => [
			start,
			start + Math.floor(token / columns),
			start + (token % columns),
		])
	})
}

/**
 * Computes rotary positions for cache rows `[from, to)` of a sequence without materializing earlier
 * rows, returning `undefined` when every entry before `to` is a token id (where row `p` always sits
 * at `[p, p, p]`).
 *
 * @param sequence - The token ids and image embeddings
 * @param from - The first cache row to compute
 * @param to - One past the last cache row to compute
 * @returns One position per row in `[from, to)`, or `undefined` when every entry is a token id
 *
 * @example
 * ```ts
 * computeRotarySlice([7, 8, 9], 1, 3) // undefined
 * ```
 */
export function computeRotarySlice(
	sequence: readonly SequenceEntry[],
	from: number,
	to: number,
): readonly RotaryPosition[] | undefined {
	if (from >= to) return []
	if (sequence.every((entry) => typeof entry === 'number')) return undefined
	const slice: RotaryPosition[] = []
	let rowCursor = 0
	let posCursor = 0
	for (let index = 0; index < sequence.length; index += 1) {
		const entry = sequence[index]
		if (entry === undefined || rowCursor >= to) break
		if (typeof entry === 'number') {
			if (rowCursor >= from) {
				slice.push([posCursor, posCursor, posCursor])
			}
			rowCursor += 1
			posCursor += 1
			continue
		}
		const { columns, rows } = entry.grid
		const count = columns * rows
		const start = Math.max(from, rowCursor)
		const stop = Math.min(to, rowCursor + count)
		for (let row = start; row < stop; row += 1) {
			const token = row - rowCursor
			slice.push([
				posCursor,
				posCursor + Math.floor(token / columns),
				posCursor + (token % columns),
			])
		}
		rowCursor += count
		posCursor += Math.max(columns, rows)
	}
	return slice
}

/**
 * Computes which axis of a `RotaryPosition` each rotary pair turns by, as llama.cpp's interleaved
 * multi-axis rotary assigns them.
 *
 * @remarks
 * Pair `i` reads sector `i % total`, `total` the sum of the four `sections`. A sector `s` turns by the
 * row (1) where `s % 3 === 1` and `s < 3 * sections[1]`, by the column (2) where `s % 3 === 2` and
 * `s < 3 * sections[2]`, by time (0) where `s % 3 === 0` and `s < 3 * sections[0]`, and otherwise by
 * the fourth axis (3), which every text and image row holds at 0, as `ggml_mrope_cache_init` reads
 * them. Every pair turns by time where the architecture holds no `sections`.
 *
 * @param architecture - The decoder's shape
 * @returns One axis per rotary pair, `rotary / 2` of them
 *
 * @example
 * ```ts
 * computeRotaryAxes({ ...architecture, rotary: 8, sections: [2, 1, 1, 0] }) // [0, 1, 2, 0]
 * ```
 */
export function computeRotaryAxes(architecture: Architecture): readonly number[] {
	const { rotary, sections } = architecture
	const half = rotary / 2
	if (sections === undefined) return Array.from({ length: half }, () => 0)
	const [time = 0, row = 0, column = 0] = sections
	const total = sections.reduce((sum, count) => sum + count, 0)
	return Array.from({ length: half }, (_, pair) => {
		const sector = pair % total
		if (sector % 3 === 1 && sector < 3 * row) return 1
		if (sector % 3 === 2 && sector < 3 * column) return 2
		if (sector % 3 === 0 && sector < 3 * time) return 0
		return 3
	})
}

/**
 * Writes a sequence's input rows from row `past` to before row `end` into the kernel memory: each
 * token id's embedding row, decoded as `readEmbeddingRow` reads it, and each image token's row of
 * values as it stands.
 *
 * @param memory - The kernel memory
 * @param embedding - The embedding matrix, as `WeightLayout.embedding` locates it
 * @param dimension - The width of each row
 * @param sequence - The token ids and image embeddings
 * @param past - The first row to write
 * @param end - The row after the last one to write
 * @param offset - The element offset the first written row lands at
 *
 * @example
 * ```ts
 * writeSequenceRows(memory, weights.embedding, 32, [7, embedding, 9], 0, 6, layout.activations + layout.residual)
 * ```
 */
export function writeSequenceRows(
	memory: WebAssembly.Memory,
	embedding: MatrixLayout,
	dimension: number,
	sequence: readonly SequenceEntry[],
	past: number,
	end: number,
	offset: number,
	override?: Float32Array,
): void {
	const view = new Float32Array(memory.buffer)
	let cursor = 0
	for (let index = 0; index < sequence.length; index += 1) {
		const entry = sequence[index]
		if (entry === undefined || cursor >= end) break
		if (typeof entry === 'number') {
			if (cursor >= past) {
				view.set(
					override === undefined
						? readEmbeddingRow(memory, embedding, dimension, entry)
						: override.subarray(entry * dimension, (entry + 1) * dimension),
					offset + (cursor - past) * dimension,
				)
			}
			cursor += 1
			continue
		}
		const count = entry.grid.columns * entry.grid.rows
		const from = Math.max(past, cursor)
		const stop = Math.min(end, cursor + count)
		for (let row = from; row < stop; row += 1) {
			const token = row - cursor
			view.set(
				entry.values.subarray(token * dimension, (token + 1) * dimension),
				offset + (row - past) * dimension,
			)
		}
		cursor += count
	}
}

/**
 * Computes where a backbone's verification round writes after its weights: `ROUND_ROWS` final state
 * rows, as many logits rows, and as many projection rows for each delta block.
 *
 * @remarks
 * The region starts on the first `MEMORY_ALIGNMENT` element boundary at or after `weights` bytes, and
 * each part starts on one, as `RoundLayout` states.
 *
 * @param architecture - The decoder's shape
 * @param weights - The number of bytes the weights end at, `WeightLayout.length`
 * @returns The layout
 *
 * @example
 * ```ts
 * computeRoundLayout(architecture, weights.length).states >= weights.length // true
 * ```
 */
export function computeRoundLayout(architecture: Architecture, weights: number): RoundLayout {
	const { dimension, vocabulary, delta } = architecture
	const blocks = computeMixers(architecture).filter((mixer) => mixer === 'delta').length
	const stride = delta === undefined ? 0 : computeDeltaProjection(delta)
	const rows = ROUND_ROWS
	const states = alignOffset(Math.ceil(weights / 4), MEMORY_ALIGNMENT)
	const logits = alignOffset(states + rows * dimension, MEMORY_ALIGNMENT)
	const projections = alignOffset(logits + rows * vocabulary, MEMORY_ALIGNMENT)
	const end = alignOffset(projections + rows * blocks * stride, MEMORY_ALIGNMENT)
	return {
		states: 4 * states,
		logits: 4 * logits,
		projections: 4 * projections,
		rows,
		length: 4 * end,
	}
}

/**
 * Refuses a verification round the backbone cannot run, with the `ARGUMENT` code, naming every
 * fault in one refusal.
 *
 * @remarks
 * A round checks a `count` that is an integer from 1 to `round.rows`, over a sequence whose last
 * `count` entries are token ids, in a memory that holds `round.length` bytes. The error's `context`
 * holds `count`, when it is faulty or the sequence ends in fewer token ids, and `bytes` and `needed`
 * when the memory is short.
 *
 * @param sequence - The round's sequence
 * @param count - The number of rows at its end the round checks
 * @param memory - The kernel memory
 * @param round - The round's layout
 *
 * @example
 * ```ts
 * checkRound([7, 9], 4, memory, round) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkRound(
	sequence: readonly SequenceEntry[],
	count: number,
	memory: WebAssembly.Memory,
	round: RoundLayout,
): void {
	const bytes = memory.buffer.byteLength
	const counted = matchesCount(count, 1) && count <= round.rows
	checkFaults(
		[
			[{ count }, counted, `count is ${count}, not an integer from 1 to ${round.rows}`],
			[
				{ count },
				!counted ||
					(count <= sequence.length &&
						sequence.slice(-count).every((entry) => typeof entry === 'number')),
				`its last ${count} entries are not all token ids`,
			],
			[
				{ bytes, needed: round.length },
				bytes >= round.length,
				`the memory holds ${bytes} bytes, fewer than the ${round.length} its round region ends at`,
			],
		],
		(named) => `A verification round refuses its input: ${named}.`,
	)
}

/**
 * Copies every delta block's convolution window and value matrices out of the kernel memory.
 *
 * @param memory - The kernel memory
 * @param architecture - The decoder's shape
 * @param layout - The memory's layout, which locates each delta block's cache
 * @param past - The number of cache rows the blocks have read
 * @returns A fresh copy, one window and one set of matrices per delta block, in layer order
 *
 * @example
 * ```ts
 * copyDeltaState(memory, architecture, layout, 12).windows.length // 18, for Qwen3.5-0.8B
 * ```
 */
export function copyDeltaState(
	memory: WebAssembly.Memory,
	architecture: Architecture,
	layout: MemoryLayout,
	past: number,
): DeltaState {
	const [window, matrix] = computeDeltaStateSizes(architecture)
	const view = new Float32Array(memory.buffer)
	const blocks = layout.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))
	return {
		past,
		windows: blocks.map((block) => view.slice(block.window, block.window + window)),
		matrices: blocks.map((block) => view.slice(block.matrix, block.matrix + matrix)),
	}
}

/**
 * Writes a copy `copyDeltaState` took back over every delta block's convolution window and value
 * matrices.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when the copy holds another number of blocks than the layout, or a
 * window or matrices of another length than the architecture's delta blocks hold.
 *
 * @param memory - The kernel memory
 * @param architecture - The decoder's shape
 * @param layout - The memory's layout, which locates each delta block's cache
 * @param state - The copy
 *
 * @example
 * ```ts
 * restoreDeltaState(memory, architecture, layout, copyDeltaState(memory, architecture, layout, 12))
 * ```
 */
export function restoreDeltaState(
	memory: WebAssembly.Memory,
	architecture: Architecture,
	layout: MemoryLayout,
	state: DeltaState,
): void {
	const [window, matrix] = computeDeltaStateSizes(architecture)
	const blocks = layout.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))
	const fits =
		state.windows.length === blocks.length &&
		state.matrices.length === blocks.length &&
		state.windows.every((copy) => copy.length === window) &&
		state.matrices.every((copy) => copy.length === matrix)
	if (!fits) {
		throw new InferError(
			`A delta state copy holds ${state.windows.length} windows and ${state.matrices.length} sets of matrices; the layout holds ${blocks.length} delta blocks of ${window} and ${matrix} values.`,
			{ code: 'ARGUMENT', context: { blocks: blocks.length, windows: state.windows.length } },
		)
	}
	const view = new Float32Array(memory.buffer)
	for (const [index, block] of blocks.entries()) {
		view.set(state.windows[index] ?? [], block.window)
		view.set(state.matrices[index] ?? [], block.matrix)
	}
}

/**
 * Computes the number of 32-bit values one delta block's convolution window holds and its value
 * matrices hold, both 0 where the architecture has no delta blocks.
 *
 * @param architecture - The decoder's shape
 * @returns The window's values and the matrices' values
 *
 * @example
 * ```ts
 * computeDeltaStateSizes(architecture) // [18432, 262144], for Qwen3.5-0.8B
 * ```
 */
export function computeDeltaStateSizes(architecture: Architecture): readonly [number, number] {
	const { delta } = architecture
	if (delta === undefined) return [0, 0]
	return [(delta.taps - 1) * computeChannels(delta), delta.values * delta.head * delta.head]
}

/**
 * Refuses a generation the backbone cannot run, with the `ARGUMENT` code, naming every fault in one
 * refusal.
 *
 * @remarks
 * A generation reads a prompt of token ids and image embeddings that fills 1 to `limit` − 1 cache
 * rows, as `countSequenceRows` counts them, so one drawn token fits within `limit`, each id a safe
 * integer from 0 to below `architecture.vocabulary`, and an `options.limit` that is absent or a
 * positive integer. An embedding's own shape is the forward's to refuse. The error's `context` holds
 * `rows`, the rows the prompt fills, when that count is out of range; `index`, the first entry that
 * holds no id of the vocabulary; and `limit`, the option's value, when it is faulty.
 *
 * @param sequence - The prompt's token ids and image embeddings
 * @param options - The generation's options
 * @param architecture - The decoder's shape
 * @param limit - The backbone's limit, the most cache rows one sequence fills
 *
 * @example
 * ```ts
 * checkGeneration([], { limit: 0 }, smollm, 128) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkGeneration(
	sequence: readonly SequenceEntry[],
	options: GenerationOptions,
	architecture: Architecture,
	limit: number,
): void {
	const rows = countSequenceRows(sequence)
	const index = sequence.findIndex(
		(entry) => typeof entry === 'number' && matchesOutOfVocabulary(entry, architecture.vocabulary),
	)
	checkFaults(
		[
			[
				{ rows },
				rows > 0 && rows < limit,
				`its prompt fills ${rows} cache rows, not 1 to ${limit - 1}`,
			],
			[
				{ index },
				index < 0,
				`entry ${index} of its prompt is no id of the ${architecture.vocabulary}-token vocabulary`,
			],
			buildLimitFault(options.limit),
		],
		(named) => `A generation refuses its input: ${named}.`,
	)
}

/**
 * Reads the shape of a draft file's one attention block, as a decoder of one block, from its
 * metadata.
 *
 * @remarks
 * A draft file is a `qwen35` file whose `block_count` counts its trunk's blocks and the
 * multi-token-prediction block after them, whose `nextn_predict_layers` is 1, and which holds that
 * block alone. Its shape reads as `readArchitecture` reads a `qwen35` file's, then keeps one block
 * and no delta blocks, so `computeMemoryLayout` lays out the cache of one attention block. Thrown
 * with the `FORMAT` code as `readArchitecture` throws, for another family, and for a
 * `nextn_predict_layers` other than 1.
 *
 * @param metadata - The draft file's metadata
 * @returns The shape of a decoder of one attention block
 *
 * @example
 * ```ts
 * readDrafterArchitecture(header.metadata).layers // 1
 * ```
 */
export function readDrafterArchitecture(metadata: ReadonlyMap<string, GGUFValue>): Architecture {
	const { delta: _delta, ...shape } = readArchitecture(metadata)
	const key = renderArchitectureKey(shape.family, 'predictors')
	const predictors = readMetadataInteger(metadata, key)
	if (shape.family !== 'qwen35' || predictors !== 1) {
		throw new InferError(
			`A draft file is a qwen35 file of one prediction block; this one is a ${shape.family} file whose ${quoteFaultText(key)} holds ${predictors ?? 'nothing'}.`,
			{ code: 'FORMAT', context: { family: shape.family, key } },
		)
	}
	return { ...shape, layers: 1 }
}

/**
 * Renames a draft file's tensors to those a decoder of one attention block reads: the draft block's
 * tensors under block 0, and its shared head normalization as the final normalization.
 *
 * @remarks
 * The draft block is the one whose `blk.N.` prefix names `nextn.eh_proj.weight`. Each of its tensors
 * moves from `blk.N.` to `blk.0.`, so its joining stage lands at the `DRAFTER_TENSORS` names, and
 * `nextn.shared_head_norm.weight` becomes `output_norm.weight`, the gain that normalizes the draft's
 * state before its logits. The file's own `output_norm.weight` goes, as llama.cpp's draft graph
 * reads the shared gain where the block holds one. Every other tensor keeps its name. Thrown with the
 * `FORMAT` code when no block holds a joining matrix, or a tensor sits under another block.
 *
 * @param tensors - The draft file's tensor records
 * @returns The renamed records, in the file's order
 *
 * @example
 * ```ts
 * mapDrafterTensors(header.tensors).some((tensor) => tensor.name === 'blk.0.attn_q.weight') // true
 * ```
 */
export function mapDrafterTensors(tensors: readonly GGUFTensor[]): readonly GGUFTensor[] {
	const joining = tensors.find(
		(tensor) => tensor.name.startsWith('blk.') && tensor.name.endsWith(`.${DRAFTER_TENSORS.block}`),
	)
	const prefix = joining?.name.slice(0, -DRAFTER_TENSORS.block.length)
	const stray = tensors.find(
		(tensor) =>
			tensor.name.startsWith('blk.') && (prefix === undefined || !tensor.name.startsWith(prefix)),
	)
	if (prefix === undefined || stray !== undefined) {
		throw new InferError(
			`A draft file holds one block, whose prefix names ${quoteFaultText(DRAFTER_TENSORS.block)}; ${prefix === undefined ? 'no block names it' : `${quoteFaultText(stray?.name ?? '')} sits under another block`}.`,
			{ code: 'FORMAT', context: { prefix: prefix ?? '', name: stray?.name ?? '' } },
		)
	}
	return tensors.flatMap((tensor): GGUFTensor[] => {
		if (tensor.name === 'output_norm.weight') return []
		if (tensor.name === `${prefix}${DRAFTER_TENSORS.norm}`) {
			return [{ ...tensor, name: 'output_norm.weight' }]
		}
		return tensor.name.startsWith(prefix)
			? [{ ...tensor, name: `blk.0.${tensor.name.slice(prefix.length)}` }]
			: [tensor]
	})
}

/**
 * Computes where every weight of a draft file sits in a drafter's memory: a decoder of one attention
 * block's weights, then the joining stage's gains and matrix.
 *
 * @remarks
 * The decoder's weights take the places `computeWeightLayout` gives the tensors `mapDrafterTensors`
 * names, after the regions `computeMemoryLayout` places. The token embedding normalization's gain,
 * the target state normalization's gain, and the `[dimension, 2 * dimension]` joining matrix follow,
 * each on a 64-byte boundary, the matrix in its file's format, `F16` widened to `F32`.
 * Thrown with the `FORMAT` code as `computeWeightLayout` throws, when a joining tensor is missing or
 * holds other extents, and when the feed-forward width is below the dimension, since the joining
 * stage's input rows of `2 * dimension` values sit in the gate and up rows.
 *
 * @param architecture - The drafter's shape, as `readDrafterArchitecture` reads it
 * @param limit - The most cache rows the drafter's block holds
 * @param tensors - The draft file's tensor records
 * @returns The layout; its `length` is the memory's bytes
 *
 * @example
 * ```ts
 * computeDrafterLayout(architecture, 128, header.tensors).projection.rows // architecture.dimension
 * ```
 */
export function computeDrafterLayout(
	architecture: Architecture,
	limit: number,
	tensors: readonly GGUFTensor[],
): DrafterLayout {
	const { dimension, width } = architecture
	if (width < dimension) {
		throw new InferError(
			`A drafter's feed-forward width of ${width} holds no joining row of ${2 * dimension} values; it needs a width of at least ${dimension}.`,
			{ code: 'FORMAT', context: { width, dimension } },
		)
	}
	const mapped = mapDrafterTensors(tensors)
	const layout = computeWeightLayout(architecture, limit, mapped)
	const named = new Map(mapped.map((tensor) => [tensor.name, tensor]))
	const joined: ReadonlyArray<readonly [name: string, dimensions: readonly number[]]> = [
		[DRAFTER_TENSORS.token, [dimension]],
		[DRAFTER_TENSORS.state, [dimension]],
		[DRAFTER_TENSORS.projection, [2 * dimension, dimension]],
	]
	for (const [name, dimensions] of joined) {
		const tensor = named.get(name)
		if (tensor === undefined || !matchesElements(tensor.dimensions, dimensions)) {
			throw new InferError(
				`The draft file's ${quoteFaultText(name)} ${tensor === undefined ? 'is missing' : `has extents [${tensor.dimensions.join(', ')}]`}; the runtime reads [${dimensions.join(', ')}].`,
				{ code: 'FORMAT', context: { name, expected: dimensions } },
			)
		}
	}
	const stored = named.get(DRAFTER_TENSORS.projection)?.format ?? 'F32'
	const format: WeightFormat = stored === 'F16' ? 'F32' : stored
	const { elements, bytes } = GGUF_BLOCKS[format]
	const token = layout.length
	const state = alignOffset(token + 4 * dimension, 4 * MEMORY_ALIGNMENT)
	const offset = alignOffset(state + 4 * dimension, 4 * MEMORY_ALIGNMENT)
	return {
		...layout,
		token,
		state,
		projection: { offset, format, rows: dimension },
		length: alignOffset(
			offset + (2 * dimension * dimension * bytes) / elements,
			4 * MEMORY_ALIGNMENT,
		),
	}
}

/**
 * Writes a draft file's weights into a drafter's memory where a drafter layout places them.
 *
 * @remarks
 * The decoder's weights go as `writeWeights` writes the tensors `mapDrafterTensors` names. The
 * joining matrix and the token embedding normalization's gain go through `writeWeights` too, over a
 * header that names them as an embedding and a final gain, so they take its format handling and its
 * block scale refusals; the target state normalization's gain is widened to 32-bit floats. The layout
 * must come from `computeDrafterLayout` over the same header. Thrown with the `FORMAT` code as
 * `writeWeights` throws.
 *
 * @param memory - The drafter's memory, at least `weights.length` bytes long
 * @param bytes - The whole draft file
 * @param header - The file's header
 * @param weights - Where the weights go
 *
 * @example
 * ```ts
 * writeDrafterWeights(memory, bytes, header, computeDrafterLayout(architecture, 128, header.tensors))
 * ```
 */
export function writeDrafterWeights(
	memory: WebAssembly.Memory,
	bytes: Uint8Array,
	header: GGUFHeader,
	weights: DrafterLayout,
): void {
	const mapped = mapDrafterTensors(header.tensors)
	writeWeights(memory, bytes, { ...header, tensors: mapped }, weights)
	const named = new Map(mapped.map((tensor) => [tensor.name, tensor]))
	const joined = [DRAFTER_TENSORS.projection, DRAFTER_TENSORS.token, DRAFTER_TENSORS.state].map(
		(name) => {
			const tensor = named.get(name)
			if (tensor === undefined) {
				throw new InferError(`The file lacks the tensor ${quoteFaultText(name)}.`, {
					code: 'FORMAT',
					context: { name },
				})
			}
			return tensor
		},
	)
	const [projection, token, state] = joined
	if (projection === undefined || token === undefined || state === undefined) return
	writeWeights(
		memory,
		bytes,
		{
			...header,
			tensors: [
				{ ...projection, name: 'token_embd.weight' },
				{ ...token, name: 'output_norm.weight' },
			],
		},
		{ embedding: weights.projection, blocks: [], norm: weights.token, length: weights.length },
	)
	const start = header.offset + state.offset
	new Uint8Array(memory.buffer).set(
		new Uint8Array(
			widenTensor(bytes.subarray(start, start + computeTensorBytes(state)), state.format).buffer,
		),
		weights.state,
	)
}

/**
 * Refuses a draft file's shape that does not fit the backbone it would propose for, with the
 * `BINDING` code, naming every fault in one refusal.
 *
 * @remarks
 * A drafter reads the backbone's final states, which are `dimension` wide, and proposes ids of the
 * backbone's vocabulary, so both must match. The error's `context` holds each differing count, the
 * drafter's and the backbone's.
 *
 * @param drafter - The draft file's shape
 * @param backbone - The backbone's shape
 *
 * @example
 * ```ts
 * checkDrafterBinding({ ...architecture, vocabulary: 1000 }, architecture) // throws a InferError with the BINDING code
 * ```
 */
export function checkDrafterBinding(drafter: Architecture, backbone: Architecture): void {
	const faults = (['vocabulary', 'dimension'] as const).filter(
		(member) => drafter[member] !== backbone[member],
	)
	if (faults.length === 0) return
	throw new InferError(
		`A draft file does not fit its backbone: ${faults
			.map((member) => `its ${member} is ${drafter[member]}, the backbone's ${backbone[member]}`)
			.join('; ')}.`,
		{
			code: 'BINDING',
			context: Object.fromEntries(
				faults.map((member) => [member, [drafter[member], backbone[member]]]),
			),
		},
	)
}

/**
 * Counts the leading rows a drafter's cache holds of a proposal's input: the rows whose token and
 * paired state both equal what the cache was fed.
 *
 * @remarks
 * Row `p` pairs the token at `p` with the state at `p − 1`, and row 0 pairs its token with no state,
 * so `states` holds one fewer entry than `tokens`, and `cached` one fewer than `fed`. A state equals
 * another when their bytes are equal, so a state rewritten with other values never reuses a row.
 *
 * @param tokens - The tokens a proposal reads
 * @param states - The states a proposal reads, one per token but the last
 * @param fed - The tokens the cache was fed
 * @param cached - The states the cache was fed, one per fed token but the last
 * @returns The number of leading rows both share, at most the shorter token list's length
 *
 * @example
 * ```ts
 * computeDrafterPrefix([7, 8, 9], [one, two], [7, 8], [one]) // 2
 * ```
 */
export function computeDrafterPrefix(
	tokens: readonly number[],
	states: readonly Float32Array[],
	fed: readonly number[],
	cached: readonly Float32Array[],
): number {
	const index = tokens.findIndex((token, row) => {
		if (row >= fed.length || token !== fed[row]) return true
		if (row === 0) return false
		const one = states[row - 1]
		const two = cached[row - 1]
		if (one === undefined || two === undefined || one.length !== two.length) return true
		const left = new Uint8Array(one.buffer, one.byteOffset, one.byteLength)
		const right = new Uint8Array(two.buffer, two.byteOffset, two.byteLength)
		return left.some((byte, at) => byte !== right[at])
	})
	return index < 0 ? Math.min(tokens.length, fed.length) : index
}

/**
 * Sums the proposed and kept counts of a generation's steps into the generation's drafter counts.
 *
 * @param results - Each step's counts, in order
 * @returns The sums, both 0 for no step
 *
 * @example
 * ```ts
 * sumDrafterResults([{ accepted: 1, generated: 2 }, { accepted: 2, generated: 2 }]) // { accepted: 3, generated: 4 }
 * ```
 */
export function sumDrafterResults(results: readonly DrafterResult[]): DrafterResult {
	return {
		accepted: results.reduce((sum, result) => sum + result.accepted, 0),
		generated: results.reduce((sum, result) => sum + result.generated, 0),
	}
}

/**
 * Computes how many characters at the end of a text could still begin a stop string: the length of
 * the longest tail that is a proper prefix of one of the stop strings.
 *
 * @remarks
 * It counts UTF-16 code units, as a string's `length` does. A tail that equals a whole stop string is
 * a match rather than a prefix, which `buildCompletion` finds first. It returns 0 when no tail
 * begins a stop string.
 *
 * @param text - The text so far
 * @param stops - The stop strings
 * @returns The length of the tail to hold back
 *
 * @example
 * ```ts
 * computeStopHoldback('Your refund is on its way.\nUs', ['\nUser:']) // 3
 * ```
 */
export function computeStopHoldback(text: string, stops: readonly string[]): number {
	return Math.max(
		0,
		...stops.map(
			(stop) =>
				Array.from(
					{ length: Math.min(stop.length - 1, text.length) },
					(_, index) => index + 1,
				).findLast((length) => text.endsWith(stop.slice(0, length))) ?? 0,
		),
	)
}

/**
 * Builds the completion text a generation's bytes settle into: their UTF-8 text up to the first stop
 * string, short of what a later token could still change.
 *
 * @remarks
 * Without `reason` the generation continues, so the text leaves out a trailing UTF-8 sequence the
 * bytes do not finish, as a streaming `TextDecoder` holds it back, and the tail `computeStopHoldback`
 * counts. Each result's text then begins with every earlier result's text over the same growing
 * bytes, so a consumer emits `result.text.slice(previous.text.length)` as the next delta and never
 * takes text back. With `reason` the generation has ended: the bytes decode whole, an unfinished
 * sequence as U+FFFD, and nothing is held back. The stop string that completes first, reading the
 * text in order, ends the text before its first character, the longest one when several complete at
 * one character, so the result does not depend on how the bytes arrived; the reason is then `stop`,
 * whether or not `reason` is given, and otherwise the result carries `reason`. The bytes decode as
 * `tokenizer.decode` decodes, so with no stop the final text equals the tokens' decoding; they hold
 * no end-of-generation token, whose bytes are its own text. Thrown with the `ARGUMENT` code when a
 * stop string is empty or not well-formed UTF-16.
 *
 * @param bytes - Every generated token's bytes, joined in order
 * @param stops - The stop strings, each left out of the text with what follows it
 * @param reason - Why the generation ended, or undefined while it continues
 * @returns The settled text, and its reason once the completion has ended
 *
 * @example
 * ```ts
 * const bytes = new TextEncoder().encode('Your refund is on its way.\nUs')
 * buildCompletion(bytes, ['\nUser:']) // { text: 'Your refund is on its way.' }
 * buildCompletion(bytes, ['\nUser:'], 'end') // { text: 'Your refund is on its way.\nUs', reason: 'end' }
 * ```
 */
export function buildCompletion(
	bytes: Uint8Array,
	stops: readonly string[],
	reason?: GenerationReason,
): CompletionResult {
	const fault = stops.findIndex((stop) => !isStop(stop))
	if (fault >= 0) {
		throw new InferError(
			`A stop string holds at least one character and is well-formed UTF-16; stop ${fault}, ${quoteFaultText(stops[fault] ?? '')}, is not.`,
			{ code: 'ARGUMENT', context: { index: fault } },
		)
	}
	const text = new TextDecoder().decode(bytes, { stream: reason === undefined })
	const match = stops
		.map((stop) => [text.indexOf(stop), stop.length] as const)
		.filter(([start]) => start >= 0)
		.toSorted(([one, size], [two, length]) => one + size - (two + length) || one - two)
		.at(0)
	if (match !== undefined) return { text: text.slice(0, match[0]), reason: 'stop' }
	if (reason !== undefined) return { text, reason }
	return { text: text.slice(0, text.length - computeStopHoldback(text, stops)) }
}

/**
 * Compresses whole 64-byte blocks into SHA-256's eight chaining words, as FIPS 180-4 § 6.2.2
 * states.
 *
 * @param words - The eight chaining words before the blocks
 * @param bytes - The bytes the blocks are read from
 * @param start - The first block's first byte in `bytes`
 * @param blocks - The number of blocks to compress, each 64 bytes from `start` on
 * @returns The eight chaining words after the blocks, a fresh frozen array
 *
 * @remarks
 * It computes in signed 32-bit integers over one message schedule of `64 * blocks` words, so a call
 * holds four bytes of schedule per byte it reads; `updateSHA256` calls it on `SHA256_BLOCKS` blocks
 * at most.
 *
 * @example
 * ```ts
 * compressSHA256(SHA256_START.words, new Uint8Array(64), 0, 1).length // 8
 * ```
 */
export function compressSHA256(
	words: readonly number[],
	bytes: Uint8Array,
	start: number,
	blocks: number,
): readonly number[] {
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	const rounds = Int32Array.from(SHA256_ROUNDS)
	const schedule = new Int32Array(64 * blocks)
	let h0 = (words[0] ?? 0) | 0
	let h1 = (words[1] ?? 0) | 0
	let h2 = (words[2] ?? 0) | 0
	let h3 = (words[3] ?? 0) | 0
	let h4 = (words[4] ?? 0) | 0
	let h5 = (words[5] ?? 0) | 0
	let h6 = (words[6] ?? 0) | 0
	let h7 = (words[7] ?? 0) | 0
	for (let block = 0; block < blocks; block += 1) {
		const at = start + block * 64
		const base = block * 64
		for (let index = 0; index < 16; index += 1) {
			schedule[base + index] = view.getInt32(at + index * 4)
		}
		for (let index = 16; index < 64; index += 1) {
			const early = schedule[base + index - 15] ?? 0
			const late = schedule[base + index - 2] ?? 0
			schedule[base + index] =
				((((late >>> 17) | (late << 15)) ^ ((late >>> 19) | (late << 13)) ^ (late >>> 10)) +
					(schedule[base + index - 7] ?? 0) +
					(((early >>> 7) | (early << 25)) ^ ((early >>> 18) | (early << 14)) ^ (early >>> 3)) +
					(schedule[base + index - 16] ?? 0)) |
				0
		}
		let a = h0
		let b = h1
		let c = h2
		let d = h3
		let e = h4
		let f = h5
		let g = h6
		let h = h7
		for (let round = 0; round < 64; round += 1) {
			const first =
				(h +
					(((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7))) +
					((e & f) ^ (~e & g)) +
					(rounds[round] ?? 0) +
					(schedule[base + round] ?? 0)) |
				0
			const second =
				((((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10))) +
					((a & b) ^ (a & c) ^ (b & c))) |
				0
			h = g
			g = f
			f = e
			e = (d + first) | 0
			d = c
			c = b
			b = a
			a = (first + second) | 0
		}
		h0 = (h0 + a) | 0
		h1 = (h1 + b) | 0
		h2 = (h2 + c) | 0
		h3 = (h3 + d) | 0
		h4 = (h4 + e) | 0
		h5 = (h5 + f) | 0
		h6 = (h6 + g) | 0
		h7 = (h7 + h) | 0
	}
	return Object.freeze([
		h0 >>> 0,
		h1 >>> 0,
		h2 >>> 0,
		h3 >>> 0,
		h4 >>> 0,
		h5 >>> 0,
		h6 >>> 0,
		h7 >>> 0,
	])
}

/**
 * Absorbs bytes into a SHA-256 computation and returns the state after them.
 *
 * @remarks
 * It compresses every whole block the state's buffered bytes and `bytes` complete, reading `bytes`
 * in place through `compressSHA256` calls of at most `SHA256_BLOCKS` blocks, and buffers the rest,
 * so splitting an input at any offsets gives the state one call over the whole input gives. It
 * changes neither argument, and its state holds a copy of the buffered bytes, so the caller can
 * reuse `bytes` after the call.
 *
 * @param state - The state before the bytes, `SHA256_START` for a fresh computation
 * @param bytes - The bytes to absorb
 * @returns A fresh frozen state
 *
 * @example
 * ```ts
 * finishSHA256(updateSHA256(SHA256_START, new TextEncoder().encode('abc')))
 * // 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
 * ```
 */
export function updateSHA256(state: SHA256State, bytes: Uint8Array): SHA256State {
	const length = state.length + bytes.length
	const fill = 64 - state.tail.length
	if (bytes.length < fill) {
		return Object.freeze({ words: state.words, tail: joinBytes([state.tail, bytes]), length })
	}
	const first = compressSHA256(state.words, joinBytes([state.tail, bytes.subarray(0, fill)]), 0, 1)
	const blocks = Math.floor((bytes.length - fill) / 64)
	const words = computePieces(fill, blocks * 64, SHA256_BLOCKS * 64).reduce(
		(previous, [start, size]) => compressSHA256(previous, bytes, start, size / 64),
		first,
	)
	// A Node Buffer's `slice` is a view, so the constructor copies the tail.
	const tail = new Uint8Array(bytes.subarray(fill + blocks * 64))
	return Object.freeze({ words, tail, length })
}

/**
 * Finishes a SHA-256 computation: pads its buffered bytes with the message length, as FIPS 180-4
 * § 5.1.1 states, and returns the digest as lowercase hexadecimal.
 *
 * @param state - The state after every byte of the message
 * @returns The digest
 *
 * @example
 * ```ts
 * finishSHA256(SHA256_START) // 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
 * ```
 */
export function finishSHA256(state: SHA256State): Digest {
	const padded = new Uint8Array(state.tail.length < 56 ? 64 : 128)
	const view = new DataView(padded.buffer)
	const bits = state.length * 8
	padded.set(state.tail)
	padded[state.tail.length] = 0x80
	view.setUint32(padded.length - 8, Math.floor(bits / 2 ** 32))
	view.setUint32(padded.length - 4, bits >>> 0)
	const words = compressSHA256(state.words, padded, 0, padded.length / 64)
	const digest = new Uint8Array(32)
	const out = new DataView(digest.buffer)
	for (let index = 0; index < 8; index += 1) {
		out.setUint32(index * 4, words[index] ?? 0)
	}
	return encodeHex(digest)
}

/**
 * Computes the SHA-256 digest of bytes, as lowercase hexadecimal.
 *
 * @remarks
 * Below `SHA256_LIMIT` bytes it digests through `crypto.subtle`, and rejects with the `HOST` code
 * where the host exposes none, such as a page served outside a secure context. From `SHA256_LIMIT`
 * bytes on it digests through `updateSHA256` in pieces of `SHA256_PIECE` bytes, yielding to the event
 * loop through `yieldTurn` before each, on any host. Both paths give the same digest.
 *
 * @param bytes - The bytes to digest
 * @returns The digest
 *
 * @example
 * ```ts
 * await digestBytes(new TextEncoder().encode('abc'))
 * // 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
 * ```
 */
export async function digestBytes(bytes: Uint8Array<ArrayBuffer>): Promise<Digest> {
	if (bytes.length >= SHA256_LIMIT) {
		const state = await computePieces(0, bytes.length, SHA256_PIECE).reduce<Promise<SHA256State>>(
			async (pending, [start, length]) => {
				const previous = await pending
				await yieldTurn()
				return updateSHA256(previous, bytes.subarray(start, start + length))
			},
			Promise.resolve(SHA256_START),
		)
		return finishSHA256(state)
	}
	if (typeof crypto !== 'object' || typeof crypto.subtle !== 'object') {
		throw new InferError(
			'Digests need crypto.subtle, which this host withholds; a page must be a secure context.',
			{ code: 'HOST' },
		)
	}
	return encodeHex(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)))
}

/**
 * Resolves in a later task of the host's event loop, after every queued microtask has run, so long
 * work lets messages, aborts, and other tasks through.
 *
 * @remarks
 * Posts one message through a fresh `MessageChannel`, which Node and every page and worker expose
 * as a global, and resolves when it arrives, then closes the channel so no port keeps the host
 * alive. A message is a task with no timer behind it: a `setTimeout(0)` yield waits for the host's
 * timer resolution, about 15.6 ms on Windows, where 17 of them read 266.6 ms and 17 message round
 * trips read 0.70 ms on one host on 2026-11-19.
 *
 * @example
 * ```ts
 * await yieldTurn()
 * ```
 */
export async function yieldTurn(): Promise<void> {
	const channel = new MessageChannel()
	return new Promise<void>((resolve) => {
		channel.port1.addEventListener(
			'message',
			() => {
				channel.port1.close()
				resolve()
			},
			{ once: true },
		)
		channel.port1.start()
		channel.port2.postMessage(undefined)
	})
}

/**
 * Yields cooperatively to the host event loop using Prioritized Task Scheduling (`scheduler.yield`)
 * when available, falling back to `setTimeout(..., 0)` so main-thread slices stay under one frame.
 *
 * @example
 * ```ts
 * await yieldFrame()
 * ```
 */
export async function yieldFrame(): Promise<void> {
	const host: unknown = globalThis
	if (isRecord(host) && isRecord(host['scheduler']) && isFunction(host['scheduler']['yield'])) {
		await host['scheduler']['yield']()
		return
	}
	await new Promise<void>((resolve) => {
		setTimeout(resolve, 0)
	})
}

/**
 * Renders a judge question's canonical content: the text whose digest is its signature.
 *
 * @remarks
 * The content is the question's form, its instructions, and its criteria, which together fix what
 * the question asks. A choice's criteria render as `[name, description]` pairs in criteria order, so
 * the option order, which is the label order, is part of the content; a score's render as its level
 * descriptions in level order; a noul's as its `true` and `false` descriptions. An absent
 * instruction or description renders as `null`. The text is `canonicalStringify` of that value, so
 * the member order of a JSON record inside an entry does not change it. The id a request keys the
 * question by is not part of it. Thrown with the `ARGUMENT` code when the question holds a value JSON
 * cannot carry.
 *
 * @param question - The question
 * @returns The canonical text
 *
 * @example
 * ```ts
 * renderQuestion({ form: 'noul', instructions: 'Is a refund owed?' })
 * // '{"criteria":{"false":null,"true":null},"form":"noul","instructions":"Is a refund owed?"}'
 * ```
 */
export function renderQuestion(question: JudgeQuestion): string {
	const criteria =
		question.form === 'choice'
			? Object.entries(question.criteria).map(([name, description]) => [name, description ?? null])
			: question.form === 'score'
				? question.criteria.map((description) => description ?? null)
				: { true: question.criteria?.true ?? null, false: question.criteria?.false ?? null }
	const text = canonicalStringify({
		form: question.form,
		instructions: question.instructions ?? null,
		criteria,
	})
	if (text === undefined) {
		throw new InferError('The question holds a value JSON cannot carry.', { code: 'ARGUMENT' })
	}
	return text
}

/**
 * Computes a judge question's signature: the SHA-256 digest of its canonical content's UTF-8 bytes.
 *
 * @remarks
 * A head file's record carries the signature of the question it answers, and an infer judge binds a
 * question to the head whose record carries the question's signature. `renderQuestion` states the
 * content. Rejects as `renderQuestion` and `digestBytes` state.
 *
 * @param question - The question
 * @returns The signature
 *
 * @example
 * ```ts
 * const record = { ...fitted, signature: await computeSignature(question) }
 * ```
 */
export async function computeSignature(question: JudgeQuestion): Promise<Digest> {
	return digestBytes(UTF8_ENCODER.encode(renderQuestion(question)))
}

/**
 * Admits a judge request before inference: its state as the text a tokenizer reads, and owned copies
 * of its questions in key order.
 *
 * @remarks
 * Mirrors the checks `AgentJudge` runs before a call. A string state is the text itself; a JSON
 * record or array state is its `JSON.stringify` text. Thrown with a `JudgeError` coded `QUESTION`
 * when the state is not a judge entry, the request holds no question, or a question fails
 * `isJudgeQuestion`, whose message names the question's id and whose context carries its faults.
 *
 * @param request - The request
 * @returns The state's text and each question with its id
 *
 * @example
 * ```ts
 * admitJudgeRequest({ state: 'Refund me', questions: { refund: { form: 'noul' } } })
 * // ['Refund me', [['refund', { form: 'noul' }]]]
 * ```
 */
export function admitJudgeRequest(
	request: JudgeRequest,
): readonly [
	state: string,
	questions: ReadonlyArray<readonly [id: string, question: JudgeQuestion]>,
] {
	const state = copyJSON(request.state)
	if (!isJudgeEntry(state)) {
		throw new JudgeError('QUESTION', 'judge error: state is not a judge entry')
	}
	const questions: unknown = request.questions
	const entries = isRecord(questions) ? Object.entries(questions) : []
	if (entries.length === 0) throw new JudgeError('QUESTION', 'judge error: no questions')
	const admitted = entries.map(([id, question]): readonly [string, JudgeQuestion] => {
		const copy = copyJSON(question)
		if (!isJudgeQuestion(copy)) {
			const faults = judgeQuestionContract.audit(copy)
			throw new JudgeError(
				'QUESTION',
				`judge error: ${describeQuestionRefusal(id, faults, judgeQuestionContract.schema)}`,
				{ context: { question: id, faults } },
			)
		}
		return [id, copy]
	})
	return [typeof state === 'string' ? state : JSON.stringify(state), admitted]
}

/**
 * Checks whether a head's labels are exactly a judge question's candidate keys, in any order.
 *
 * @remarks
 * The candidate keys are those `collectQuestionKeys` lists: a choice's option names, a score's level
 * indexes as text, and `true` and `false` for a noul.
 *
 * @param question - The question
 * @param labels - The head's labels
 * @returns True if the labels and the candidate keys hold the same strings; false otherwise
 *
 * @example
 * ```ts
 * matchesHeadLabels({ form: 'noul' }, ['false', 'true']) // true
 * matchesHeadLabels({ form: 'score', criteria: [null, null] }, ['low', 'high']) // false
 * ```
 */
export function matchesHeadLabels(question: JudgeQuestion, labels: readonly string[]): boolean {
	const keys = collectQuestionKeys(question)
	return keys.length === labels.length && keys.every((key) => labels.includes(key))
}

/**
 * Builds a judge answer from a head's distribution over its labels.
 *
 * @remarks
 * A choice answer names each option in criteria order, a score answer lists each level in level
 * order, and a noul answer carries the probability of the `true` label. The labels must be the
 * question's candidate keys, as `matchesHeadLabels` checks; a key the labels lack reads `NaN`.
 *
 * @param question - The question the head answers
 * @param labels - The head's labels, in output order
 * @param probabilities - The head's probability of each label, in label order
 * @returns The answer
 *
 * @example
 * ```ts
 * buildHeadAnswer({ form: 'noul' }, ['false', 'true'], [0.2, 0.8]) // { form: 'noul', noul: 0.8 }
 * ```
 */
export function buildHeadAnswer(
	question: JudgeQuestion,
	labels: readonly string[],
	probabilities: readonly number[],
): JudgeAnswer {
	const keys = collectQuestionKeys(question)
	const values = keys.map((key) => probabilities[labels.indexOf(key)] ?? Number.NaN)
	if (question.form === 'noul') {
		return { form: 'noul', noul: probabilities[labels.indexOf('true')] ?? Number.NaN }
	}
	if (question.form === 'score') return { form: 'score', probabilities: values }
	return {
		form: 'choice',
		probabilities: Object.fromEntries(keys.map((key, index) => [key, values[index] ?? Number.NaN])),
	}
}

/**
 * Refuses head weights that do not fit a label count, with the `ARGUMENT` code.
 *
 * @remarks
 * The width is `mean.length`, at least 1. The matrix holds `labels * width` values, the bias
 * `labels`, and the scale `width`. Every value is finite, and every scale is positive.
 *
 * @param weights - The head's weights
 * @param labels - The number of labels
 *
 * @example
 * ```ts
 * checkHeadWeights({ ...weights, scale: Float32Array.of(0, 1) }, 2) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkHeadWeights(weights: HeadWeights, labels: number): void {
	const { matrix, bias, mean, scale } = weights
	const width = mean.length
	if (
		width === 0 ||
		matrix.length !== labels * width ||
		bias.length !== labels ||
		scale.length !== width
	) {
		throw new InferError(
			`A head over ${labels} labels and ${width} features holds ${labels * width} weights, ${labels} biases, and ${width} means and scales.`,
			{
				code: 'ARGUMENT',
				context: { labels, width, matrix: matrix.length, bias: bias.length, scale: scale.length },
			},
		)
	}
	if (
		![matrix, bias, mean].every((values) => values.every(Number.isFinite)) ||
		!scale.every((value) => Number.isFinite(value) && value > 0)
	) {
		throw new InferError(
			'A head holds finite weights, biases, and means, and positive finite scales.',
			{ code: 'ARGUMENT' },
		)
	}
}

/**
 * Reads a head file's weights, held in memory, for a label count.
 *
 * @remarks
 * Reads the `HEAD_TENSORS` tensors: the width is the matrix's inner extent, and the extents are
 * `[width, labels]` for the matrix, `[labels]` for the bias, and `[width]` for the mean and the
 * scale, innermost first. Thrown with the `FORMAT` code, as `readNamedTensor` states, when a tensor
 * is missing or has other extents.
 *
 * @param bytes - The whole head file
 * @param header - The file's header
 * @param labels - The number of labels the record names
 * @returns The weights
 *
 * @example
 * ```ts
 * readHeadWeights(bytes, header, record.labels.length).mean.length // 576
 * ```
 */
export function readHeadWeights(
	bytes: Uint8Array,
	header: GGUFHeader,
	labels: number,
): HeadWeights {
	const width =
		header.tensors.find((tensor) => tensor.name === HEAD_TENSORS.matrix)?.dimensions[0] ?? 0
	return {
		matrix: readNamedTensor(bytes, header, HEAD_TENSORS.matrix, [width, labels]),
		bias: readNamedTensor(bytes, header, HEAD_TENSORS.bias, [labels]),
		mean: readNamedTensor(bytes, header, HEAD_TENSORS.mean, [width]),
		scale: readNamedTensor(bytes, header, HEAD_TENSORS.scale, [width]),
	}
}

/**
 * Builds the bytes of a head file: its owned `orkestrel.*` record and its weights.
 *
 * @remarks
 * The metadata is `headRecordToMetadata` of the record, and the tensors are the `HEAD_TENSORS`
 * tensors in F32, little-endian, each aligned to `GGUF_ALIGNMENT`. Thrown with the `RECORD` code
 * when the record fails `admitHeadRecord`, and with the `ARGUMENT` code when the weights fail
 * `checkHeadWeights` for the record's label count.
 *
 * @param record - The head's record
 * @param weights - The head's weights
 * @returns The file's bytes
 *
 * @example
 * ```ts
 * const head = await createHead(new MemorySource(buildHeadGGUF(record, weights)), { backbone })
 * ```
 */
export function buildHeadGGUF(record: HeadRecord, weights: HeadWeights): Uint8Array<ArrayBuffer> {
	const metadata = headRecordToMetadata(record)
	const labels = record.labels.length
	checkHeadWeights(weights, labels)
	const width = weights.mean.length
	const parts: ReadonlyArray<
		readonly [name: string, dimensions: readonly number[], values: Float32Array]
	> = [
		[HEAD_TENSORS.matrix, [width, labels], weights.matrix],
		[HEAD_TENSORS.bias, [labels], weights.bias],
		[HEAD_TENSORS.mean, [width], weights.mean],
		[HEAD_TENSORS.scale, [width], weights.scale],
	]
	const ends = parts.map((_, index) =>
		parts
			.slice(0, index + 1)
			.reduce((total, [, , values]) => alignOffset(total + 4 * values.length, GGUF_ALIGNMENT), 0),
	)
	const data = new Uint8Array(ends.at(-1) ?? 0)
	const view = new DataView(data.buffer)
	for (const [index, [, , values]] of parts.entries()) {
		const offset = ends[index - 1] ?? 0
		for (let element = 0; element < values.length; element += 1) {
			view.setFloat32(offset + 4 * element, values[element] ?? Number.NaN, true)
		}
	}
	return buildGGUF(
		metadata,
		parts.map(([name, dimensions], index) => ({
			name,
			dimensions,
			format: 'F32',
			offset: ends[index - 1] ?? 0,
		})),
		data,
	)
}

/**
 * Builds the `messages` value a chat template reads from a conversation: one mapping per message,
 * holding `role`, `content`, and optional `reasoning_content`, `tool_calls`, and `tool_call_id`.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when the conversation is not an array, or with the message's
 * position in `context.index` when a message lacks a string `role` or valid `content`, mixes
 * multimodal array `content` with non-empty `images`, or carries malformed `thinking`, `calls`,
 * or `call`.
 *
 * @param messages - The conversation
 * @returns The template's `messages` value
 *
 * @example
 * ```ts
 * buildChatMessages([{ id: 'm1', role: 'user', content: 'Hi' }])[0]
 * // Map { 'role' => 'user', 'content' => 'Hi' }
 * ```
 */
export function buildChatMessages(messages: readonly Message[]): readonly TemplateRuntimeValue[] {
	const conversation: unknown = messages
	if (!isArray(conversation)) {
		throw new InferError('A chat template renders an array of messages.', { code: 'ARGUMENT' })
	}
	const projected: TemplateRuntimeValue[] = []
	for (let index = 0; index < conversation.length; index += 1) {
		const message: unknown = conversation[index]
		if (!isRecord(message) || !isString(message.role)) {
			throw new InferError(
				`The message at index ${index} holds no string role for the chat template.`,
				{ code: 'ARGUMENT', context: { index } },
			)
		}
		const content: unknown = message.content
		const images: unknown = message.images
		const imageParts: TemplateRuntimeValue[] = []
		if (isString(content)) {
			if (images !== undefined) {
				if (!isArray(images)) {
					throw new InferError(
						`The message at index ${index} holds invalid images for the chat template.`,
						{ code: 'ARGUMENT', context: { index } },
					)
				}
				for (const image of images) {
					if (!isString(image)) {
						throw new InferError(
							`The message at index ${index} holds invalid images for the chat template.`,
							{ code: 'ARGUMENT', context: { index } },
						)
					}
					imageParts.push(
						new Map<string, TemplateRuntimeValue>([
							['type', 'image'],
							['image', image],
						]),
					)
				}
			}
		} else if (isArray(content)) {
			if (images !== undefined && (!isArray(images) || images.length > 0)) {
				throw new InferError(
					`The message at index ${index} cannot mix array content with images for the chat template.`,
					{ code: 'ARGUMENT', context: { index } },
				)
			}
			for (const part of content) {
				if (!isRecord(part) && !isMap(part)) {
					throw new InferError(
						`The message at index ${index} holds an invalid content part for the chat template.`,
						{ code: 'ARGUMENT', context: { index } },
					)
				}
			}
		} else {
			throw new InferError(
				`The message at index ${index} holds no string or array content for the chat template.`,
				{ code: 'ARGUMENT', context: { index } },
			)
		}
		const projectedContent: TemplateRuntimeValue = isString(content)
			? imageParts.length > 0
				? [
						...imageParts,
						...(content === ''
							? []
							: [
									new Map<string, TemplateRuntimeValue>([
										['type', 'text'],
										['text', content],
									]),
								]),
					]
				: content
			: content.map((part) => normalizeTemplateValue(part))
		const entries: Array<[string, TemplateRuntimeValue]> = [
			['role', message.role],
			['content', projectedContent],
		]
		const thinking: unknown = message.thinking
		if (thinking !== undefined) {
			if (!isString(thinking)) {
				throw new InferError(
					`The message at index ${index} holds non-string thinking for the chat template.`,
					{ code: 'ARGUMENT', context: { index } },
				)
			}
			entries.push(['reasoning_content', thinking])
		}
		const calls: unknown = message.calls
		if (calls !== undefined) {
			if (!isArray(calls)) {
				throw new InferError(
					`The message at index ${index} holds non-array calls for the chat template.`,
					{ code: 'ARGUMENT', context: { index } },
				)
			}
			const projectedCalls: TemplateRuntimeValue[] = []
			for (const item of calls) {
				if (
					!isRecord(item) ||
					!isString(item.name) ||
					!isRecord(item.arguments) ||
					(item.id !== undefined && !isString(item.id))
				) {
					throw new InferError(
						`The message at index ${index} holds an invalid tool call for the chat template.`,
						{ code: 'ARGUMENT', context: { index } },
					)
				}
				const fn = new Map<string, TemplateRuntimeValue>([
					['name', item.name],
					['arguments', normalizeTemplateValue(item.arguments)],
				])
				const callEntries: Array<[string, TemplateRuntimeValue]> = []
				if (isString(item.id)) callEntries.push(['id', item.id])
				callEntries.push(['type', 'function'], ['function', fn])
				projectedCalls.push(new Map(callEntries))
			}
			entries.push(['tool_calls', projectedCalls])
		}
		const callId: unknown = message.call
		if (callId !== undefined) {
			if (!isString(callId)) {
				throw new InferError(
					`The message at index ${index} holds a non-string call id for the chat template.`,
					{ code: 'ARGUMENT', context: { index } },
				)
			}
			entries.push(['tool_call_id', callId])
		}
		projected.push(new Map(entries))
	}
	return projected
}

/**
 * Resolves the sampler options an infer provider builds each call's sampler from: each key the
 * options set, and the `INFER_PROVIDER_SAMPLER` value of each other key.
 *
 * @remarks
 * Each key defaults on its own, so a set `seed` keeps the default temperature, top-k, and top-p. An
 * absent `seed` stays absent, so each call's sampler draws its own. A set `presence` passes through,
 * and an absent one stays absent, so the sampler applies no penalty, as Ollama's default
 * `presence_penalty` of 0 applies none.
 *
 * @param options - The provider's sampler options
 * @returns The effective sampler options
 *
 * @example
 * ```ts
 * resolveProviderSampler({ seed: 7 }) // { temperature: 0.8, topK: 40, topP: 0.9, seed: 7 }
 * ```
 */
export function resolveProviderSampler(options: SamplerOptions = {}): SamplerOptions {
	return {
		temperature: options.temperature ?? INFER_PROVIDER_SAMPLER.temperature,
		topK: options.topK ?? INFER_PROVIDER_SAMPLER.topK,
		topP: options.topP ?? INFER_PROVIDER_SAMPLER.topP,
		...(options.minP === undefined ? {} : { minP: options.minP }),
		...(options.presence === undefined ? {} : { presence: options.presence }),
		...(options.frequency === undefined ? {} : { frequency: options.frequency }),
		...(options.repeat === undefined ? {} : { repeat: options.repeat }),
		...(options.window === undefined ? {} : { window: options.window }),
		...(options.bias === undefined ? {} : { bias: options.bias }),
		...(options.seed === undefined ? {} : { seed: options.seed }),
	}
}

/**
 * Refuses an infer provider's options with the `ARGUMENT` code, naming every fault in one refusal.
 *
 * @remarks
 * `limit` is absent or a positive integer. Each stop string holds at least one character and is
 * well-formed UTF-16, as `buildCompletion` admits it. `template` and `format` are not both set,
 * because each one renders every conversation. `model` is absent or a non-empty string, `think`
 * and `truncate` are absent or booleans, `replay` is absent or `'none' | 'turn' | 'all'`, `shift`
 * is absent or a valid `ShiftOptions`, `drafter` is absent or a `DrafterInterface` (and cannot
 * combine with `shift`), and `timeout` is absent or a positive finite number up to
 * `MAX_TIMEOUT_MS`. The provider's sampler options are `checkSamplerOptions`'s to refuse.
 *
 * @param options - The provider's validated options
 *
 * @example
 * ```ts
 * checkProviderOptions({ limit: 0, stop: [''] }) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkProviderOptions(
	options: Pick<
		InferProviderOptions,
		| 'model'
		| 'limit'
		| 'stop'
		| 'template'
		| 'format'
		| 'think'
		| 'replay'
		| 'shift'
		| 'drafter'
		| 'truncate'
		| 'timeout'
	>,
): void {
	const stops = options.stop ?? []
	const indices = stops.flatMap((stop, index) => (isStop(stop) ? [] : [index]))
	checkFaults(
		[
			buildLimitFault(options.limit),
			[
				{ stop: indices },
				indices.length === 0,
				`its stop strings ${indices.map((index) => `${index}, ${quoteFaultText(stops[index] ?? '')},`).join(' and ')} are not strings of at least one character in well-formed UTF-16`,
			],
			[
				{ format: true },
				options.template === undefined || options.format === undefined,
				'it sets both template and format, and each one renders every conversation; set one',
			],
			[
				{ model: options.model },
				options.model === undefined || isNonEmptyString(options.model),
				`its model is ${quoteFaultText(String(options.model))}, not a non-empty string`,
			],
			[
				{ think: options.think },
				options.think === undefined || isBoolean(options.think),
				`its think is ${String(options.think)}, not a boolean`,
			],
			[
				{ replay: options.replay },
				options.replay === undefined || isThinkingReplay(options.replay),
				`its replay is ${quoteFaultText(String(options.replay))}, not "none", "turn", or "all"`,
			],
			[
				{ shift: options.shift },
				options.shift === undefined || isShiftOptions(options.shift),
				'its shift does not carry a non-negative integer keep and positive integer discard',
			],
			[
				{ drafter: options.drafter },
				options.drafter === undefined || isDrafter(options.drafter),
				'its drafter does not satisfy DrafterInterface',
			],
			[
				{ shift: true, drafter: true },
				options.shift === undefined || options.drafter === undefined,
				'it sets both shift and drafter, and context shift runs only without a drafter',
			],
			[
				{ truncate: options.truncate },
				options.truncate === undefined || isBoolean(options.truncate),
				`its truncate is ${String(options.truncate)}, not a boolean`,
			],
			[
				{ timeout: options.timeout },
				options.timeout === undefined ||
					(isPositiveNumber(options.timeout) && options.timeout <= MAX_TIMEOUT_MS),
				`its timeout is ${renderNumber(options.timeout)}, not a positive finite number up to ${MAX_TIMEOUT_MS}`,
			],
		],
		(named) => `An infer provider refuses its options: ${named}.`,
	)
}

/**
 * Drops leading prompt entries so the retained suffix fits within `limit` cache rows, returning
 * `sequence` unchanged when it already fits and an empty list when `limit` is below 1 or the final
 * entry alone exceeds `limit`.
 *
 * @param sequence - The prompt entries (token ids and image embeddings)
 * @param limit - Maximum cache rows to keep
 * @returns The trailing entries fitting within `limit` rows
 *
 * @example
 * ```ts
 * truncateSequence([1, 2, 3, 4], 2) // [3, 4]
 * ```
 */
export function truncateSequence(
	sequence: readonly SequenceEntry[],
	limit: number,
): readonly SequenceEntry[] {
	if (limit <= 0 || sequence.length === 0) return []
	if (countSequenceRows(sequence) <= limit) return sequence
	let rows = 0
	let start = sequence.length
	for (let index = sequence.length - 1; index >= 0; index -= 1) {
		const entry = sequence[index]
		const cost =
			typeof entry === 'number' ? 1 : entry === undefined ? 0 : entry.grid.columns * entry.grid.rows
		if (rows + cost > limit) break
		rows += cost
		start = index
	}
	return sequence.slice(start)
}

/**
 * Encodes an infer provider's rendered prompt with the base file's tokenizer, keeping exactly one
 * leading beginning-of-sequence token where the tokenizer prepends one.
 *
 * @remarks
 * The tokenizer prepends its `begin` id when the base file's `add_bos_token` holds, which
 * `encode('')` reads as that one id. A chat template that writes `bos_token` itself at the start of
 * its text then encodes to a second leading `begin`, and this drops that second copy. Where the
 * tokenizer prepends nothing, the prompt keeps every token its text encodes to, a leading `begin` the
 * template wrote included.
 *
 * @param tokenizer - The base file's tokenizer
 * @param text - The rendered prompt
 * @returns The prompt's token ids
 *
 * @example
 * ```ts
 * encodeProviderPrompt(tokenizer, '<|im_start|>user\nhi<|im_end|>\n') // one leading begin id where it prepends one
 * ```
 */
export function encodeProviderPrompt(
	tokenizer: TokenizerInterface,
	text: string,
): readonly number[] {
	const tokens = tokenizer.encode(text)
	const prefix = tokenizer.encode('')
	return prefix.length === 1 && tokens[0] === prefix[0] && tokens[1] === prefix[0]
		? tokens.slice(1)
		: tokens
}

/**
 * Refuses a provider request that asks for more than an infer provider generates, with the
 * `ARGUMENT` code, naming every refused field in one refusal.
 *
 * @remarks
 * Constrained decoding enforces direct JSON output without a reasoning prefix, so setting
 * `options.think` to `true` alongside `options.schema` is refused. A provider without a chat
 * format renders no tool and replays no tool call, so it refuses a non-empty `tools` and every
 * message whose `calls` holds an entry; a provider with a format admits them. A provider reads
 * images only with an encoder beside its format, so without both it refuses every message whose
 * `images` holds an entry. Both template and format modes admit `options.schema` and
 * `options.think` alone. The error's `context` holds `tools`, the advertised tool names; `schema`
 * and `think`, each `true`, when combined; and `images` and `calls`, the ids of the messages that
 * carry them.
 *
 * @param messages - The conversation
 * @param tools - The tools the request advertises, if any
 * @param options - The request's per-call options, if any
 * @param formatted - If `true`, the provider renders with a chat format and admits tools and calls;
 * if `false`, it refuses them. Default: `false`
 * @param encoded - If `true`, the provider holds an encoder beside its format and admits images; if
 * `false`, it refuses them. Default: `false`
 *
 * @example
 * ```ts
 * checkProviderRequest([{ id: 'm1', role: 'user', content: 'Hi' }], undefined, { schema: { type: 'boolean' }, think: true }) // throws a InferError with the ARGUMENT code
 * ```
 */
export function checkProviderRequest(
	messages: readonly Message[],
	tools?: ProviderRequest['tools'],
	options?: ProviderStreamOptions,
	formatted = false,
	encoded = false,
): void {
	const names = formatted ? [] : (tools ?? []).map((tool) => tool.name)
	const images = messages.flatMap((message) =>
		!(formatted && encoded) && (message.images?.length ?? 0) > 0 ? [message.id] : [],
	)
	const calls = messages.flatMap((message) =>
		!formatted && (message.calls?.length ?? 0) > 0 ? [message.id] : [],
	)
	checkFaults(
		[
			[
				{ tools: names },
				names.length === 0,
				`tools advertises ${names.map((name) => quoteFaultText(name)).join(', ')}, and infer calls no tool without a chat format`,
			],
			[
				{ schema: true, think: true },
				options?.schema === undefined || options.think !== true,
				'options.think is true alongside options.schema, and constrained decoding requires direct JSON output without a reasoning prefix',
			],
			[
				{ images },
				images.length === 0,
				`the messages ${images.map((id) => quoteFaultText(id)).join(', ')} carry images, which infer reads only with an encoder beside a chat format`,
			],
			[
				{ calls },
				calls.length === 0,
				`the messages ${calls.map((id) => quoteFaultText(id)).join(', ')} carry tool calls, which infer does not replay without a chat format`,
			],
		],
		(named) => `An infer provider refuses its request: ${named}. Send it without them.`,
	)
}

/**
 * Finds the ids of the tokens a Qwen3.5 projector's image rows sit between, `<|vision_start|>` and
 * `<|vision_end|>`, as llama.cpp's `mtmd` writes them for a `qwen3vl_merger` projector.
 *
 * @remarks
 * Each text must encode to exactly one token, past the beginning-of-sequence id the tokenizer
 * prepends, as a control token of the base file's vocabulary does.
 *
 * @param tokenizer - The base file's tokenizer
 * @returns The opening and closing ids, or undefined when either text encodes to other than one token
 *
 * @example
 * ```ts
 * findImageChatTokens(tokenizer) // [248053, 248054] on Qwen3.5's vocabulary
 * ```
 */
export function findImageChatTokens(
	tokenizer: TokenizerInterface,
): readonly [open: number, close: number] | undefined {
	const prefix = tokenizer.encode('').length
	const [open, close] = ['<|vision_start|>', '<|vision_end|>'].map((text) =>
		tokenizer.encode(text).slice(prefix),
	)
	const [first] = open ?? []
	const [last] = close ?? []
	return open?.length === 1 && close?.length === 1 && first !== undefined && last !== undefined
		? [first, last]
		: undefined
}

/**
 * Refuses an infer provider's image encoder when its images cannot reach the backbone, with the
 * `ARGUMENT` code, naming every fault in one refusal.
 *
 * @remarks
 * An encoder needs a `format`, which writes each image's tag. The encoder's `projector.projection`
 * equals the backbone's `architecture.dimension`, since each row it writes stands in place of a
 * token embedding; the backbone's architecture holds `sections`, the rotary axes of image rows; and
 * the tokenizer holds the tokens `findImageChatTokens` finds. Options without an encoder pass. The
 * error's `context` holds `format`, `false`, when the format is absent; `projection` and `dimension`
 * when they differ; `sections`, `false`, when the architecture holds none; and `tokens`, `false`,
 * when the tokenizer lacks them.
 *
 * @param options - The provider's backbone, format, and encoder
 *
 * @example
 * ```ts
 * checkImageChatOptions({ backbone, encoder }) // throws a InferError with the ARGUMENT code: no format
 * ```
 */
export function checkImageChatOptions(
	options: Pick<InferProviderOptions, 'backbone' | 'format' | 'encoder'>,
): void {
	const { backbone, encoder } = options
	if (encoder === undefined) return
	const { projection } = encoder.projector
	const { dimension, sections } = backbone.architecture
	checkFaults(
		[
			[
				{ format: false },
				options.format !== undefined,
				'it sets an encoder without a format, and only a format writes the tags images take',
			],
			[
				{ projection, dimension },
				projection === dimension,
				`its encoder writes rows of ${projection} values, and the backbone reads rows of ${dimension}`,
			],
			[
				{ sections: false },
				sections !== undefined,
				'its backbone holds no rotary sections, so it reads no image rows',
			],
			[
				{ tokens: false },
				findImageChatTokens(backbone.tokenizer) !== undefined,
				'its tokenizer holds no <|vision_start|> and <|vision_end|> tokens, which image rows sit between',
			],
		],
		(named) => `An infer provider refuses its options: ${named}.`,
	)
}

/**
 * Decodes an image file to 8-bit red, green, and blue samples, telling its format by its signature
 * as llama.cpp's `stb_image` does.
 *
 * @remarks
 * A file that opens with `PNG_SIGNATURE` decodes as `decodePNG` states. A file that opens with a
 * JPEG start-of-image marker, `0xFF` and `JPEG_MARKERS.start`, decodes as `decodeJPEG` states. Any
 * other file refuses with the `FORMAT` code and its first bytes in hexadecimal, at most 8 of them, in
 * `signature`.
 *
 * @param bytes - The file's bytes
 * @returns The decoded image
 *
 * @example
 * ```ts
 * decodeImage(png) // { width: 13, height: 11, samples: Uint8Array(429) }
 * ```
 */
export function decodeImage(bytes: Uint8Array): Raster {
	if (PNG_SIGNATURE.every((byte, index) => bytes[index] === byte)) return decodePNG(bytes)
	if (bytes[0] === 0xff && bytes[1] === JPEG_MARKERS.start) return decodeJPEG(bytes)
	const signature = encodeHex(bytes.subarray(0, 8))
	throw new InferError(
		`The image opens with the bytes ${signature === '' ? '(none)' : signature}, which are neither a PNG nor a JPEG signature; send a PNG or JPEG file.`,
		{ code: 'FORMAT', context: { signature } },
	)
}

/**
 * Encodes every image a conversation's messages carry into embedding rows, in conversation order, as
 * Ollama numbers them.
 *
 * @remarks
 * Each image is read as canonical padded Base64 by `decodeBase64`, decoded by `decodeImage`,
 * prepared for the encoder's projector by `prepareImage`, and checked by `checkEncoderImage` before
 * the first encode, so a refused image costs no encode. Then each encodes in turn. A text that is not
 * Base64 refuses with the `ARGUMENT` code, naming each one by its message's id and its index, in
 * `images`; the other refusals are those helpers' and the encoder's. A conversation without images
 * returns an empty list and never calls the encoder.
 *
 * @param messages - The conversation, in order
 * @param encoder - The vision encoder
 * @param signal - Cancels the encodes; they then reject with the `ABORT` code
 * @returns One embedding per image, in conversation order
 *
 * @example
 * ```ts
 * const embeddings = await encodeImages([{ id: 'm1', role: 'user', content: 'What is this?', images: [png] }], encoder)
 * embeddings.length // 1
 * ```
 */
export async function encodeImages(
	messages: readonly Message[],
	encoder: EncoderInterface,
	signal?: AbortSignal,
): Promise<readonly ImageEmbedding[]> {
	const texts = messages.flatMap((message) =>
		(message.images ?? []).map((text, index) => ({ message: message.id, index, text })),
	)
	const decoded = texts.map(({ text }) => decodeBase64(text))
	const faults = texts.flatMap(({ message, index }, position) =>
		decoded[position] === undefined ? [{ message, index }] : [],
	)
	checkFaults(
		[
			[
				{ images: faults },
				faults.length === 0,
				`the images ${faults.map(({ message, index }) => `${index} of ${quoteFaultText(message)}`).join(', ')} are not canonical Base64 text`,
			],
		],
		(named) => `An infer provider refuses its request: ${named}.`,
	)
	const tensors = decoded.flatMap((bytes) =>
		bytes === undefined ? [] : [prepareImage(decodeImage(bytes), encoder.projector)],
	)
	for (const tensor of tensors) checkEncoderImage(tensor, encoder.projector, encoder.limit)
	const embeddings: ImageEmbedding[] = []
	for (const tensor of tensors) embeddings.push(await encoder.encode(tensor, signal))
	return embeddings
}

/**
 * Builds the fault-table row of a PDF source, which passes for a `Uint8Array` or a value that
 * `@orkestrel/pdf`'s `isPDFSource` accepts.
 *
 * @param source - The source's value
 * @returns The row, whose `detail` holds the source's `typeof`
 *
 * @example
 * ```ts
 * buildPDFSourceFault('file.pdf') // [{ source: 'string' }, false, 'its source is not a Uint8Array or a PDFSourceInterface']
 * ```
 */
export function buildPDFSourceFault(source: unknown): CheckFault {
	return [
		{ source: typeof source },
		source instanceof Uint8Array || isPDFSource(source),
		'its source is not a Uint8Array or a PDFSourceInterface',
	]
}

/**
 * Resolves the zero-based page indices a PDF request reads: the indices given, in their order, or
 * every page of the document in order when none are given.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code, naming every index past the document's last page, and carrying
 * them in `pages` and the document's page count in `count`.
 *
 * @param pages - The requested indices, or undefined for every page
 * @param count - The document's page count
 * @returns The indices to read, in order
 *
 * @example
 * ```ts
 * resolvePDFPages(undefined, 3) // [0, 1, 2]
 * resolvePDFPages([2, 0], 3) // [2, 0]
 * ```
 */
export function resolvePDFPages(
	pages: readonly number[] | undefined,
	count: number,
): readonly number[] {
	if (pages === undefined) return Array.from({ length: count }, (_, index) => index)
	const past = pages.filter((index) => index >= count)
	checkFaults(
		[
			[
				{ pages: past, count },
				past.length === 0,
				`the pages ${past.join(', ')} are past the document's last page, of the ${count} indexed from 0`,
			],
		],
		(named) => `A PDF request refuses its pages: ${named}.`,
	)
	return pages
}

/**
 * Renders a PDF's pages into PNG images, as canonical padded Base64 text a message's `images` carry
 * to an infer provider.
 *
 * @remarks
 * Each page renders at the grid `@orkestrel/pdf`'s `computePDFGrid` computes for the options'
 * `preset`, `tokens`, and `align`, so each side is a multiple of `align` and a provider whose
 * projector's `patch * merge` equals it prepares the image with no resize. Every page renders through
 * the grid, a scanned page included, so the token budget always holds. Pages render one at a time in
 * the order `pages` gives. A source that is not a `Uint8Array` or a PDF source, options that
 * `isPDFRenderImagesOptions` refuses, and a page index past the document's last page refuse with the
 * `ARGUMENT` code before any page renders; a signal aborted before the call refuses with the `ABORT`
 * code. The PDF reader's own refusals, and an abort while it reads or renders, reject with its
 * `PDFError`, whose `code` names the condition.
 *
 * @param source - The PDF's bytes or a random-access PDF source
 * @param options - The pages, the token budget, the alignment, and the reader's safety caps
 * @param signal - Cancels the reads and renders
 * @returns One PNG image per page, as Base64 text, in page order
 *
 * @example
 * ```ts
 * const images = await renderPDFImages(bytes, { preset: 'balanced' })
 * await provider.generate([{ id: 'm1', role: 'user', content: 'What is the total?', images }], signal)
 * ```
 */
export async function renderPDFImages(
	source: PDFSourceInput,
	options?: PDFRenderImagesOptions,
	signal?: AbortSignal,
): Promise<readonly string[]> {
	checkFaults(
		[
			buildPDFSourceFault(source),
			[
				{ options: typeof options },
				options === undefined || isPDFRenderImagesOptions(options),
				'its options are not a record of optional pages of non-negative integers, a preset of "sparse", "balanced", or "dense", positive integer tokens and align, and a limits record',
			],
		],
		(named) => `A PDF render refuses its request: ${named}.`,
	)
	checkSignal(signal, 'The PDF render')
	const { pages, limits, ...grid } = options ?? {}
	const document = await createPDFDocument(source, {
		...(limits === undefined ? {} : { limits }),
		...(signal === undefined ? {} : { signal }),
	})
	const images: string[] = []
	for (const index of resolvePDFPages(pages, document.count)) {
		const page = await document.page(index, signal)
		const raster = await createPDFPageRenderer(page, grid).render(signal)
		images.push(encodeBase64(await raster.png()))
	}
	return images
}

/**
 * Encodes a PDF's pages into embedding rows with a caller-owned encoder, rendering each page at the
 * encoder's own grid so its samples reach the encoder with no resize.
 *
 * @remarks
 * Each page renders at the grid `@orkestrel/pdf`'s `computePDFGrid` computes for a budget of `tokens`,
 * else `preset`'s tokens in `PDF_GRID_PRESET_TOKENS`, capped at the encoder's `limit`, aligned to the
 * projector's `patch * merge`. `prepareImage` then finds the raster already at its grid and normalizes
 * the rendered samples in place of a resized copy. A page that renders under `IMAGE_TOKEN_FLOOR`
 * tokens, which a budget near the floor can give, is enlarged by `computeImageGrid` and resized as
 * any image is, and that enlarged grid can pass a `limit` near the floor. Each page is checked by
 * `checkEncoderImage`, which refuses such a page with the `ARGUMENT` code before its encode, and
 * encoded before the next renders, in the order `pages` gives. The encoder is neither created nor
 * destroyed here. A source that is not a `Uint8Array` or a PDF source, an encoder that `isEncoder`
 * refuses, options that `isPDFEncodePagesOptions` refuses, and a page index past the document's last
 * page refuse with the `ARGUMENT` code before any page renders; a signal aborted before the call
 * refuses with the `ABORT` code. The PDF reader's own refusals, and an abort while it reads or renders,
 * reject with its `PDFError`; an abort while the encoder runs rejects with the `ABORT` code, as
 * `encode` states.
 *
 * @param source - The PDF's bytes or a random-access PDF source
 * @param encoder - The vision encoder, which the caller owns
 * @param options - The pages, the token budget, and the reader's safety caps
 * @param signal - Cancels the reads, renders, and encodes
 * @returns One embedding per page, in page order
 *
 * @example
 * ```ts
 * const embeddings = await encodePDFPages(bytes, encoder, { pages: [0] })
 * embeddings[0].grid.columns * embeddings[0].grid.rows <= encoder.limit // true
 * ```
 */
export async function encodePDFPages(
	source: PDFSourceInput,
	encoder: EncoderInterface,
	options?: PDFEncodePagesOptions,
	signal?: AbortSignal,
): Promise<readonly ImageEmbedding[]> {
	checkFaults(
		[
			buildPDFSourceFault(source),
			[
				{ encoder: typeof encoder },
				isEncoder(encoder),
				'its encoder does not satisfy EncoderInterface',
			],
			[
				{ options: typeof options },
				options === undefined || isPDFEncodePagesOptions(options),
				'its options are not a record of optional pages of non-negative integers, a preset of "sparse", "balanced", or "dense", positive integer tokens, and a limits record',
			],
		],
		(named) => `A PDF encode refuses its request: ${named}.`,
	)
	checkSignal(signal, 'The PDF encode')
	const { projector, limit } = encoder
	const tokens = Math.min(
		options?.tokens ?? PDF_GRID_PRESET_TOKENS[options?.preset ?? 'balanced'],
		limit,
	)
	const align = projector.patch * projector.merge
	const document = await createPDFDocument(source, {
		...(options?.limits === undefined ? {} : { limits: options.limits }),
		...(signal === undefined ? {} : { signal }),
	})
	const embeddings: ImageEmbedding[] = []
	for (const index of resolvePDFPages(options?.pages, document.count)) {
		const page = await document.page(index, signal)
		const result = await createPDFPageRenderer(page, { tokens, align }).render(signal)
		const tensor = prepareImage(
			{ width: result.width, height: result.height, samples: result.pixels },
			projector,
		)
		checkEncoderImage(tensor, projector, limit)
		embeddings.push(await encoder.encode(tensor, signal))
	}
	return embeddings
}

/**
 * Builds a backbone sequence from a rendered prompt and its images' rows, as Ollama's runner and
 * llama.cpp's `mtmd` place them.
 *
 * @remarks
 * Image `K`'s rows replace the first copy of the tag `[img-K]` in the text, between the tokens
 * `findImageChatTokens` finds. As `mtmd` assigns images to their tags in text order, the first tag
 * in the text takes the first embedding, whatever its number. Each text piece encodes as its own
 * text, and the beginning-of-sequence id the tokenizer prepends opens the sequence alone, as
 * `encodeProviderPrompt` keeps it; the space Ollama's renderer writes after a tag stays in the
 * text after the image. Without embeddings, the sequence is `encodeProviderPrompt`'s. A text that
 * lacks an image's tag refuses with the `ARGUMENT` code and the image numbers in `images`, and a
 * tokenizer without those tokens refuses with the `FORMAT` code.
 *
 * @param tokenizer - The base file's tokenizer
 * @param text - The rendered prompt, with its image tags
 * @param embeddings - The images' rows, in conversation order
 * @returns The sequence
 *
 * @example
 * ```ts
 * buildImageSequence(tokenizer, '<|im_start|>user\n[img-0] What is this?', [embedding])
 * // [...'<|im_start|>user\n', open, embedding, close, ...' What is this?']
 * ```
 */
export function buildImageSequence(
	tokenizer: TokenizerInterface,
	text: string,
	embeddings: readonly ImageEmbedding[],
): readonly SequenceEntry[] {
	if (embeddings.length === 0) return encodeProviderPrompt(tokenizer, text)
	const tokens = findImageChatTokens(tokenizer)
	if (tokens === undefined) {
		throw new InferError(
			'The tokenizer holds no <|vision_start|> and <|vision_end|> tokens, which image rows sit between; load a base whose vocabulary holds them.',
			{ code: 'FORMAT' },
		)
	}
	const tags = embeddings.map((_, index) => `[img-${index}]`)
	const starts = tags.map((tag) => text.indexOf(tag))
	const missing = starts.flatMap((start, index) => (start < 0 ? [index] : []))
	if (missing.length > 0) {
		throw new InferError(
			`The prompt holds no tag for the images ${missing.join(', ')}; each image's rows replace the first copy of its [img-K] tag.`,
			{ code: 'ARGUMENT', context: { images: missing } },
		)
	}
	const cuts = starts
		.map((start, index) => [start, start + (tags[index] ?? '').length] as const)
		.toSorted(([one], [two]) => one - two)
	const pieces = [
		...cuts.map(([start], index) => text.slice(cuts[index - 1]?.[1] ?? 0, start)),
		text.slice(cuts.at(-1)?.[1] ?? 0),
	]
	const [open, close] = tokens
	const prefix = tokenizer.encode('').length
	return pieces.flatMap<SequenceEntry>((piece, index) => {
		const ids =
			index === 0 ? encodeProviderPrompt(tokenizer, piece) : tokenizer.encode(piece).slice(prefix)
		const embedding = embeddings[index]
		return embedding === undefined ? ids : [...ids, open, embedding, close]
	})
}

/**
 * Computes the token usage of one infer provider call: the prompt's tokens, and the generated tokens
 * with an end-of-generation draw counted.
 *
 * @remarks
 * A generation never yields the end-of-generation token it draws, yet that draw costs a forward, so
 * `completion` counts it when `reason` is `end`, as Ollama's `eval_count` does. `total` is the sum
 * of `prompt` and `completion`.
 *
 * @param prompt - The prompt's token count
 * @param tokens - The count of tokens the generation yielded
 * @param reason - Why the generation ended, or undefined while it runs or after a stop string
 * @returns The usage
 *
 * @example
 * ```ts
 * computeCompletionUsage(12, 3, 'end') // { prompt: 12, completion: 4, total: 16 }
 * ```
 */
export function computeCompletionUsage(
	prompt: number,
	tokens: number,
	reason?: GenerationReason,
): NonNullable<ProviderResult['usage']> {
	const completion = reason === 'end' ? tokens + 1 : tokens
	return { prompt, completion, total: prompt + completion }
}

/**
 * Checks whether a code point is white space as Go's `unicode.IsSpace` reads it.
 *
 * @remarks
 * The set is tab to carriage return, space, U+0085, U+00A0, U+1680, U+2000 to U+200A, U+2028,
 * U+2029, U+202F, U+205F, and U+3000. It holds U+0085, which JavaScript's `trim` keeps, and not
 * U+FEFF, which JavaScript's `trim` strips.
 *
 * @param code - The code point
 * @returns True if Go reads the code point as white space; false otherwise
 *
 * @example
 * ```ts
 * matchesGoSpace(0x85) // true
 * matchesGoSpace(0xfeff) // false
 * ```
 */
export function matchesGoSpace(code: number): boolean {
	return (
		(code >= 0x09 && code <= 0x0d) ||
		code === 0x20 ||
		code === 0x85 ||
		code === 0xa0 ||
		code === 0x1680 ||
		(code >= 0x2000 && code <= 0x200a) ||
		code === 0x2028 ||
		code === 0x2029 ||
		code === 0x202f ||
		code === 0x205f ||
		code === 0x3000
	)
}

/**
 * Returns text without the leading white space Go's `strings.TrimLeftFunc` drops with
 * `unicode.IsSpace`.
 *
 * @param text - The text
 * @returns The text from its first code point that `matchesGoSpace` refuses
 *
 * @example
 * ```ts
 * trimGoSpaceStart('\u0085 hi ') // 'hi '
 * ```
 */
export function trimGoSpaceStart(text: string): string {
	for (let index = 0; index < text.length; index += 1) {
		if (!matchesGoSpace(text.charCodeAt(index))) return text.slice(index)
	}
	return ''
}

/**
 * Returns text without the trailing white space Go's `strings.TrimRightFunc` drops with
 * `unicode.IsSpace`.
 *
 * @param text - The text
 * @returns The text through its last code point that `matchesGoSpace` refuses
 *
 * @example
 * ```ts
 * trimGoSpaceEnd(' hi\u0085') // ' hi'
 * ```
 */
export function trimGoSpaceEnd(text: string): string {
	for (let index = text.length - 1; index >= 0; index -= 1) {
		if (!matchesGoSpace(text.charCodeAt(index))) return text.slice(0, index + 1)
	}
	return ''
}

/**
 * Returns text without the white space at either end that Go's `strings.TrimSpace` drops.
 *
 * @remarks
 * It differs from JavaScript's `trim` at U+0085, which it strips, and at U+FEFF, which it keeps.
 *
 * @param text - The text
 * @returns The trimmed text
 *
 * @example
 * ```ts
 * trimGoSpace(`${String.fromCodePoint(0x85, 0xfeff)}Hi\n`).length // 3, as U+FEFF stays
 * ```
 */
export function trimGoSpace(text: string): string {
	return trimGoSpaceEnd(trimGoSpaceStart(text))
}

/**
 * Splits text at the first copy of a tag as Ollama's parsers' `splitAtTag` does: the text before
 * it without its trailing white space, and the text after it without its leading white space.
 *
 * @param text - The text, which holds the tag
 * @param tag - The tag
 * @returns The text before the tag and the text after it, each trimmed as Go trims them
 *
 * @example
 * ```ts
 * splitGoTag('Late. </think>\n\nShips.', '</think>') // ['Late.', 'Ships.']
 * ```
 */
export function splitGoTag(text: string, tag: string): readonly [before: string, after: string] {
	const index = text.indexOf(tag)
	if (index === -1) return [text, '']
	return [trimGoSpaceEnd(text.slice(0, index)), trimGoSpaceStart(text.slice(index + tag.length))]
}

/**
 * Computes where the held suffix of a streamed piece starts, as Ollama's parsers hold one back: the
 * longest tail that begins one of the tags, with the white space before it.
 *
 * @remarks
 * The overlap is the longest suffix of the text that is a prefix of a tag, the whole tag included,
 * as Ollama's `overlap` reads it. The white space before that suffix is held too, as
 * `trailingWhitespaceLen` reads it, so a piece with no overlap holds its trailing white space.
 *
 * @param text - The text read so far and not yet settled
 * @param tags - The tags a later piece could complete
 * @returns The index where the held text starts, and the overlap's length
 *
 * @example
 * ```ts
 * computeHeldSuffix('Late. </th', ['</think>']) // [5, 4]
 * ```
 */
export function computeHeldSuffix(
	text: string,
	tags: readonly string[],
): readonly [start: number, overlap: number] {
	const overlap = Math.max(
		0,
		...tags.map((tag) => {
			const longest = Math.min(tag.length, text.length)
			return (
				Array.from({ length: longest }, (_, index) => longest - index).find((length) =>
					text.endsWith(tag.slice(0, length)),
				) ?? 0
			)
		}),
	)
	const before = text.slice(0, text.length - overlap)
	return [trimGoSpaceEnd(before).length, overlap]
}

/**
 * Renders a number as Go's `encoding/json` writes a 64-bit float.
 *
 * @remarks
 * It writes the shortest decimal that reads back to the number, in exponent form below 10⁻⁶ and from
 * 10²¹ in size, as JavaScript's `String` writes it, and `-0` for negative zero, which `String`
 * writes as `0`.
 *
 * @param value - A finite number
 * @returns The number's JSON text
 *
 * @example
 * ```ts
 * renderGoNumber(-0) // '-0'
 * renderGoNumber(1e-7) // '1e-7'
 * ```
 */
export function renderGoNumber(value: number): string {
	return Object.is(value, -0) ? '-0' : String(value)
}

/**
 * Renders a number as Go's `fmt` package writes a 64-bit float with the `%v` verb.
 *
 * @remarks
 * `%v` is `strconv.FormatFloat` with the `g` format and the shortest digits: exponent form, with a
 * signed exponent of at least 2 digits, when the decimal exponent is below −4 or at least 6, and
 * plain digits otherwise. So 1,000,000 renders as `1e+06` and 123,456 as `123456`. Negative zero
 * renders as `-0`, and the infinities and NaN as `+Inf`, `-Inf`, and `NaN`.
 *
 * @param value - The number
 * @returns The number's `%v` text
 *
 * @example
 * ```ts
 * renderGoFloat(1e6) // '1e+06'
 * renderGoFloat(0.00001) // '1e-05'
 * ```
 */
export function renderGoFloat(value: number): string {
	if (Number.isNaN(value)) return 'NaN'
	if (!Number.isFinite(value)) return value > 0 ? '+Inf' : '-Inf'
	if (value === 0) return Object.is(value, -0) ? '-0' : '0'
	const sign = value < 0 ? '-' : ''
	const [mantissa = '', power = '0'] = Math.abs(value).toExponential().split('e')
	const digits = mantissa.replace('.', '')
	const exponent = Number(power)
	if (exponent < -4 || exponent >= 6) {
		const fraction = digits.length > 1 ? `.${digits.slice(1)}` : ''
		const size = String(Math.abs(exponent)).padStart(2, '0')
		return `${sign}${digits.slice(0, 1)}${fraction}e${exponent < 0 ? '-' : '+'}${size}`
	}
	if (exponent < 0) return `${sign}0.${'0'.repeat(-exponent - 1)}${digits}`
	const whole = digits.slice(0, exponent + 1).padEnd(exponent + 1, '0')
	const fraction = digits.slice(exponent + 1)
	return `${sign}${whole}${fraction.length > 0 ? `.${fraction}` : ''}`
}

/**
 * Renders a string as Go's `json.Marshal` writes it: quoted, with Go's escapes and its HTML escapes.
 *
 * @remarks
 * A quote and a backslash take a backslash; backspace, form feed, line feed, carriage return, and
 * tab take their short escapes; every other code below U+0020 takes a `\u00XX` escape with lowercase
 * hex; `<`, `>`, and `&` take the `u003c`, `u003e`, and `u0026` escapes after a backslash; and
 * U+2028 and U+2029 take the `u2028` and `u2029` escapes. A lone surrogate writes U+FFFD, as Go
 * writes a JSON escape it cannot hold.
 *
 * @param text - The text
 * @returns The quoted JSON text
 *
 * @example
 * ```ts
 * renderGoString('a<b') // '"a\\u003cb"'
 * ```
 */
export function renderGoString(text: string): string {
	const body = Array.from(text, (character) => {
		const code = character.codePointAt(0) ?? 0
		if (character === '"' || character === '\\') return `\\${character}`
		if (code === 0x08) return '\\b'
		if (code === 0x0c) return '\\f'
		if (code === 0x0a) return '\\n'
		if (code === 0x0d) return '\\r'
		if (code === 0x09) return '\\t'
		if (code < 0x20 || code === 0x3c || code === 0x3e || code === 0x26) {
			return `\\u${code.toString(16).padStart(4, '0')}`
		}
		if (code === 0x2028 || code === 0x2029) return `\\u${code.toString(16)}`
		if (code >= 0xd800 && code <= 0xdfff) return String.fromCodePoint(0xfffd)
		return character
	})
	return `"${body.join('')}"`
}

/**
 * Renders a value as Go's `json.Marshal` writes it: compact, each object's members in their listed
 * order, and every string as `renderGoString` writes it.
 *
 * @param value - The value
 * @returns The compact JSON text
 *
 * @example
 * ```ts
 * renderGoJSON({ members: [['b', 1], ['a', [true, null]]] }) // '{"b":1,"a":[true,null]}'
 * ```
 */
export function renderGoJSON(value: GoValue): string {
	if (value === null) return 'null'
	if (isBoolean(value)) return String(value)
	if (isNumber(value)) return renderGoNumber(value)
	if (isString(value)) return renderGoString(value)
	if (isArray<GoValue>(value)) return `[${value.map((entry) => renderGoJSON(entry)).join(',')}]`
	return `{${value.members.map(([key, entry]) => `${renderGoString(key)}:${renderGoJSON(entry)}`).join(',')}}`
}

/**
 * Adds a space after each `:` and `,` outside the strings of compact JSON text, as Ollama's
 * `AddJSONSpaces` does for a rendered tool definition.
 *
 * @param text - Compact JSON text
 * @returns The text with the spaces added and every string unchanged
 *
 * @example
 * ```ts
 * spaceGoJSON('{"a":"x,y","b":[1,2]}') // '{"a": "x,y", "b": [1, 2]}'
 * ```
 */
export function spaceGoJSON(text: string): string {
	return text.replace(/"(?:[^"\\]|\\.)*"|[:,]/g, (match) =>
		match === ':' || match === ',' ? `${match} ` : match,
	)
}

/**
 * Compares two object keys in the order Go's `encoding/json` writes a map's keys: by their UTF-8
 * bytes, which is code point order.
 *
 * @param left - One key
 * @param right - The other key
 * @returns A negative number when `left` sorts first, a positive one when `right` does, else 0
 *
 * @example
 * ```ts
 * compareGoKeys('10', '9') // negative
 * ```
 */
export function compareGoKeys(left: string, right: string): number {
	const first = Array.from(left, (character) => character.codePointAt(0) ?? 0)
	const second = Array.from(right, (character) => character.codePointAt(0) ?? 0)
	const index = first.findIndex((code, at) => code !== second[at])
	if (index === -1) return first.length - second.length
	return index >= second.length ? 1 : (first[index] ?? 0) - (second[index] ?? 0)
}

/**
 * Builds the value Go decodes a JSON value into as an `any` and writes back: each object a map,
 * whose keys Go writes in sorted order.
 *
 * @param value - The JSON value
 * @returns The value, with each object's members sorted by `compareGoKeys`
 *
 * @example
 * ```ts
 * buildGoValue({ b: 1, a: 2 }) // { members: [['a', 2], ['b', 1]] }
 * ```
 */
export function buildGoValue(value: JSONValue): GoValue {
	if (value === null || isBoolean(value) || isNumber(value) || isString(value)) return value
	if (isArray<JSONValue>(value)) return value.map((entry) => buildGoValue(entry))
	return {
		members: Object.keys(value)
			.toSorted(compareGoKeys)
			.map((key): readonly [string, GoValue] => [key, buildGoValue(value[key] ?? null)]),
	}
}

/**
 * Finds the member of a JSON object that Go's decoder sets a struct field from: the last key, in
 * the object's order, that equals the field's name in any letter case.
 *
 * @param record - The JSON object
 * @param name - The struct field's JSON name
 * @returns The member's value, or undefined when no key folds to the name
 *
 * @example
 * ```ts
 * findGoField({ type: 'object', Type: 'string' }, 'type') // 'string'
 * ```
 */
export function findGoField(
	record: Readonly<Record<string, JSONValue>>,
	name: string,
): JSONValue | undefined {
	const folded = name.toUpperCase().toLowerCase()
	const key = Object.keys(record).findLast((entry) => entry.toUpperCase().toLowerCase() === folded)
	return key === undefined ? undefined : record[key]
}

/**
 * Collects the members of a JSON object that Go's tool schema types do not model, in sorted key
 * order, as Ollama's `marshalWithExtra` writes them after the modeled fields.
 *
 * @param record - The JSON object
 * @param known - The modeled field names, matched in any letter case
 * @returns The unmodeled members, sorted by `compareGoKeys`
 *
 * @example
 * ```ts
 * collectGoExtras({ type: 'string', minimum: 1, format: 'date' }, ['type']) // [['format', 'date'], ['minimum', 1]]
 * ```
 */
export function collectGoExtras(
	record: Readonly<Record<string, JSONValue>>,
	known: readonly string[],
): GoObject['members'] {
	const folded = new Set(known.map((name) => name.toUpperCase().toLowerCase()))
	return Object.keys(record)
		.filter((key) => !folded.has(key.toUpperCase().toLowerCase()))
		.toSorted(compareGoKeys)
		.map((key): readonly [string, GoValue] => [key, buildGoValue(record[key] ?? null)])
}

/**
 * Builds the refusal of a tool definition that Ollama's request decoder refuses, with the
 * `ARGUMENT` code.
 *
 * @param path - The key path of the refused member, from the tool's name
 * @param expected - The shape Go's struct field reads
 * @param value - The refused value
 * @returns The infer error, whose `context` holds `path`
 *
 * @example
 * ```ts
 * buildGoFieldError('refund.parameters.type', 'a string', 7) // a InferError with the ARGUMENT code
 * ```
 */
export function buildGoFieldError(path: string, expected: string, value: unknown): InferError {
	const found = value === null ? 'null' : isArray(value) ? 'an array' : `of type ${typeof value}`
	return new InferError(
		`A Qwen3.5 format refuses the tool member ${quoteFaultText(path)}: it is ${found}, and Ollama's request decoder reads ${expected} there.`,
		{ code: 'ARGUMENT', context: { path } },
	)
}

/**
 * Reads a JSON member Go decodes into a `string` field: absent stays absent, `null` reads as the
 * empty string, and any other value refuses.
 *
 * @param value - The member's value, or undefined when absent
 * @param path - The member's key path, for the refusal
 * @returns The string, or undefined when the member is absent
 *
 * @example
 * ```ts
 * readGoString(null, 'refund.description') // ''
 * ```
 */
export function readGoString(value: unknown, path: string): string | undefined {
	if (value === undefined) return undefined
	if (value === null) return ''
	if (isString(value)) return value
	throw buildGoFieldError(path, 'a string', value)
}

/**
 * Reads a JSON member Go decodes into a `[]string` field: absent and `null` stay absent, a `null`
 * entry reads as the empty string, and any other value refuses.
 *
 * @param value - The member's value, or undefined when absent
 * @param path - The member's key path, for the refusal
 * @returns The strings, or undefined when the member is absent or `null`
 *
 * @example
 * ```ts
 * readGoStrings(['order', null], 'refund.parameters.required') // ['order', '']
 * ```
 */
export function readGoStrings(value: unknown, path: string): readonly string[] | undefined {
	if (value === undefined || value === null) return undefined
	if (isArray(value) && value.every((entry) => entry === null || isString(entry))) {
		return value.map((entry) => (isString(entry) ? entry : ''))
	}
	throw buildGoFieldError(path, 'an array of strings', value)
}

/**
 * Builds a tool property as Ollama's `ToolProperty` writes it: `anyOf`, `type`, `items`,
 * `description`, `enum`, `properties`, and `required`, each left out when empty, then every
 * unmodeled member in sorted key order.
 *
 * @remarks
 * `type` writes one type as a string and several as an array, and a `null` type reads as one empty
 * type, as `PropertyType`'s decoder reads it. A `null` property reads as an empty one. A member Go
 * cannot decode into its field refuses with the `ARGUMENT` code.
 *
 * @param value - The property's JSON value
 * @param path - The property's key path, for a refusal
 * @returns The property's members, in Go's order
 *
 * @example
 * ```ts
 * buildGoProperty({ description: 'Order', type: 'integer' }, 'refund.parameters.properties.order') // { members: [['type', 'integer'], ['description', 'Order']] }
 * ```
 */
export function buildGoProperty(value: JSONValue, path: string): GoObject {
	if (value === null) return { members: [] }
	if (!isRecord(value)) throw buildGoFieldError(path, 'an object', value)
	const record: Readonly<Record<string, JSONValue>> = value
	const anyOf = findGoField(record, 'anyOf')
	const type = findGoField(record, 'type')
	const items = findGoField(record, 'items')
	const description = readGoString(findGoField(record, 'description'), `${path}.description`)
	const enumeration = findGoField(record, 'enum')
	const properties = findGoField(record, 'properties')
	const required = readGoStrings(findGoField(record, 'required'), `${path}.required`)
	if (anyOf !== undefined && anyOf !== null && !isArray(anyOf)) {
		throw buildGoFieldError(`${path}.anyOf`, 'an array of objects', anyOf)
	}
	if (enumeration !== undefined && enumeration !== null && !isArray(enumeration)) {
		throw buildGoFieldError(`${path}.enum`, 'an array', enumeration)
	}
	const types =
		type === undefined
			? undefined
			: isString(type) || type === null
				? [type ?? '']
				: readGoStrings(type, `${path}.type`)
	const members: GoObject['members'] = [
		...(isArray<JSONValue>(anyOf) && anyOf.length > 0
			? [
					[
						'anyOf',
						anyOf.map((entry, index) => buildGoProperty(entry, `${path}.anyOf.${index}`)),
					] as const,
				]
			: []),
		...(types === undefined || types.length === 0
			? []
			: [['type', types.length === 1 ? (types[0] ?? '') : [...types]] as const]),
		...(items === undefined || items === null ? [] : [['items', buildGoValue(items)] as const]),
		...(description === undefined || description === ''
			? []
			: [['description', description] as const]),
		...(isArray<JSONValue>(enumeration) && enumeration.length > 0
			? [['enum', enumeration.map((entry) => buildGoValue(entry))] as const]
			: []),
		...(properties === undefined || properties === null
			? []
			: [['properties', buildGoProperties(properties, `${path}.properties`)] as const]),
		...(required === undefined || required.length === 0 ? [] : [['required', required] as const]),
	]
	return {
		members: [
			...members,
			...collectGoExtras(record, [
				'anyOf',
				'type',
				'items',
				'description',
				'enum',
				'properties',
				'required',
			]),
		],
	}
}

/**
 * Builds a tool schema's `properties` as Ollama's `ToolPropertiesMap` writes it: each property in
 * the request's key order, as `buildGoProperty` builds it. A JavaScript object enumerates
 * array-index keys, integers below 2^32 − 1, first, so the request's order holds for other keys
 * alone.
 *
 * @param value - The `properties` member's JSON value
 * @param path - The member's key path, for a refusal
 * @returns The properties, in the object's enumeration order
 *
 * @example
 * ```ts
 * buildGoProperties({ order: { type: 'integer' } }, 'refund.parameters.properties') // { members: [['order', { members: [['type', 'integer']] }]] }
 * ```
 */
export function buildGoProperties(value: JSONValue, path: string): GoObject {
	if (!isRecord(value)) throw buildGoFieldError(path, 'an object', value)
	return {
		members: Object.entries(value).map(([key, entry]): readonly [string, GoValue] => [
			key,
			buildGoProperty(entry ?? null, `${path}.${key}`),
		]),
	}
}

/**
 * Builds a tool definition as Ollama's `qwen3.5` renderer marshals it: Go's `Tool` struct, with
 * `type` `function`, then the function's `name`, its `description` when not empty, and its
 * `parameters` in `ToolFunctionParameters`' field order.
 *
 * @remarks
 * The definition is the one `@orkestrel/ollama` sends on the wire. `parameters` writes `type`, then
 * `$defs`, `items`, and `required`, each left out when empty, then `properties`, which writes `null`
 * when absent, then every unmodeled member in sorted key order. Go matches a struct field's name in
 * any letter case, and the last such key wins. Absent parameters write Go's zero value, an empty
 * `type` and a `null` `properties`. Parameters that are not a JSON object, and a member Go cannot
 * decode into its field, refuse with the `ARGUMENT` code.
 *
 * @param definition - The tool definition
 * @returns The tool, in Go's member order
 *
 * @example
 * ```ts
 * renderGoJSON(buildGoTool({ name: 'refund' })) // '{"type":"function","function":{"name":"refund","parameters":{"type":"","properties":null}}}'
 * ```
 */
export function buildGoTool(definition: NonNullable<ProviderRequest['tools']>[number]): GoObject {
	const path = definition.name
	const parameters = definition.parameters ?? {}
	if (!isJSONValue(parameters) || !isRecord(parameters)) {
		throw buildGoFieldError(`${path}.parameters`, 'a JSON object', parameters)
	}
	const record: Readonly<Record<string, JSONValue>> = parameters
	const type = readGoString(findGoField(record, 'type'), `${path}.parameters.type`) ?? ''
	const definitions = findGoField(record, '$defs')
	const items = findGoField(record, 'items')
	const required = readGoStrings(findGoField(record, 'required'), `${path}.parameters.required`)
	const properties = findGoField(record, 'properties')
	return {
		members: [
			['type', 'function'],
			[
				'function',
				{
					members: [
						['name', definition.name],
						...(definition.description === undefined || definition.description === ''
							? []
							: [['description', definition.description] as const]),
						[
							'parameters',
							{
								members: [
									['type', type],
									...(definitions === undefined || definitions === null
										? []
										: [['$defs', buildGoValue(definitions)] as const]),
									...(items === undefined || items === null
										? []
										: [['items', buildGoValue(items)] as const]),
									...(required === undefined || required.length === 0
										? []
										: [['required', required] as const]),
									[
										'properties',
										properties === undefined || properties === null
											? null
											: buildGoProperties(properties, `${path}.parameters.properties`),
									],
									...collectGoExtras(record, ['type', '$defs', 'items', 'required', 'properties']),
								],
							},
						],
					],
				},
			],
		],
	}
}

/**
 * Finds the first member of a Go object with a key.
 *
 * @param value - The value, read when it is a `GoObject`
 * @param key - The key
 * @returns The member's value, or undefined when the value is no object or holds no such key
 *
 * @example
 * ```ts
 * findGoMember({ members: [['name', 'refund']] }, 'name') // 'refund'
 * ```
 */
export function findGoMember(value: GoValue | undefined, key: string): GoValue | undefined {
	if (
		value === undefined ||
		value === null ||
		typeof value !== 'object' ||
		isArray<GoValue>(value)
	) {
		return undefined
	}
	return value.members.find(([name]) => name === key)?.[1]
}

/**
 * Collects the types a tool call's parameter is typed by, as Ollama's `parseToolCall` reads them:
 * from the first tool of the call's name, the property of the parameter's name, its `anyOf` members'
 * types pooled when it has any, and its own `type` otherwise.
 *
 * @param tools - The tools, as `buildGoTool` builds them
 * @param name - The call's function name
 * @param parameter - The parameter's name
 * @returns The types, in schema order, or none when no tool or property matches
 *
 * @example
 * ```ts
 * collectToolTypes([buildGoTool({ name: 'refund', parameters: { properties: { order: { type: 'integer' } } } })], 'refund', 'order') // ['integer']
 * ```
 */
export function collectToolTypes(
	tools: readonly GoObject[],
	name: string,
	parameter: string,
): readonly string[] {
	const tool = tools.find((entry) => findGoMember(findGoMember(entry, 'function'), 'name') === name)
	const property = findGoMember(
		findGoMember(findGoMember(findGoMember(tool, 'function'), 'parameters'), 'properties'),
		parameter,
	)
	const anyOf = findGoMember(property, 'anyOf')
	const sources: readonly GoValue[] =
		isArray<GoValue>(anyOf) && anyOf.length > 0 ? anyOf : [property ?? null]
	return sources.flatMap((source) => {
		const type = findGoMember(source, 'type')
		if (isString(type)) return [type]
		return isArray<GoValue>(type) ? type.filter((entry) => isString(entry)) : []
	})
}

/**
 * Types one tool call argument's text by its declared types, as Ollama's `parseTypedToolValue` does.
 *
 * @remarks
 * `null` in any letter case is null; with no type the text is a string. Otherwise the types try in
 * the order boolean, integer, number, array, object, and string. A sole `boolean` type reads text
 * other than `true` or `false` as `false`, and a sole `integer`, `number`, `array`, or `object` type
 * keeps text it cannot read as a string. An integral number reads as an integer, and one at 2⁶³ or
 * more in size reads as −2⁶³, as Go's conversion gives on the x86-64 host Ollama runs on. An array
 * or object is JSON text, and `null` there reads as null. Each object's keys are sorted as Go writes
 * a map. A `number` that reads as NaN, which a JSON reply cannot carry, refuses with the `FORMAT`
 * code, as Ollama's reply then fails to encode.
 *
 * @param text - The argument's text
 * @param types - The declared types, as `collectToolTypes` collects them
 * @returns The typed value
 *
 * @example
 * ```ts
 * typeToolArgument('7', ['integer']) // 7
 * typeToolArgument('yes', ['boolean']) // false
 * ```
 */
export function typeToolArgument(text: string, types: readonly string[]): JSONValue {
	if (text.toLowerCase() === 'null') return null
	if (types.length === 0) return text
	const sole = types.length === 1
	const kinds = new Set(types)
	if (kinds.has('boolean')) {
		const lower = text.toLowerCase()
		if (lower === 'true' || lower === 'false') return lower === 'true'
		if (sole) return false
	}
	if (kinds.has('integer')) {
		const integer = parseGoInteger(text)
		if (integer !== undefined) return integer
		if (sole) return text
	}
	if (kinds.has('number')) {
		const number = parseGoFloat(text)
		if (number !== undefined) {
			if (Number.isNaN(number)) {
				throw new InferError(
					`A Qwen3.5 reply's tool argument ${quoteFaultText(text)} types as NaN under the number type, which a JSON reply cannot carry.`,
					{ code: 'FORMAT', context: { text } },
				)
			}
			if (number !== Math.trunc(number)) return number
			return Math.abs(number) < 2 ** 63 ? number + 0 : -(2 ** 63)
		}
		if (sole) return text
	}
	if (kinds.has('array')) {
		const parsed = parseJSON(text)
		if (parsed === null) return null
		if (isArray(parsed) && isJSONValue(parsed)) return normalizeToolValue(parsed)
		if (sole) return text
	}
	if (kinds.has('object')) {
		const parsed = parseJSON(text)
		if (parsed === null) return null
		if (isRecord(parsed) && isJSONValue(parsed)) return normalizeToolValue(parsed)
		if (sole) return text
	}
	return text
}

/**
 * Normalizes a JSON value to the form Ollama's reply writes a decoded tool argument in: each
 * object's keys in Go's sorted map order. A JavaScript object enumerates array-index keys,
 * integers below 2^32 − 1, first, so Go's order holds for other keys alone.
 *
 * @param value - The JSON value
 * @returns The value with each object rebuilt in sorted key order
 *
 * @example
 * ```ts
 * Object.keys(normalizeToolValue({ b: 1, a: 2 }) ?? {}) // ['a', 'b']
 * ```
 */
export function normalizeToolValue(value: JSONValue): JSONValue {
	if (isArray<JSONValue>(value)) return value.map((entry) => normalizeToolValue(entry))
	if (!isRecord(value)) return value
	const record: Readonly<Record<string, JSONValue>> = value
	return Object.fromEntries(
		Object.keys(record)
			.toSorted(compareGoKeys)
			.map((key) => [key, normalizeToolValue(record[key] ?? null)]),
	)
}

/**
 * Escapes text as Go's `xml.EscapeText` does, for the `name` attribute Ollama's tool-call reader
 * writes.
 *
 * @remarks
 * `"`, `'`, `&`, `<`, `>`, tab, line feed, and carriage return take `&#34;`, `&#39;`, `&amp;`,
 * `&lt;`, `&gt;`, `&#x9;`, `&#xA;`, and `&#xD;`, and a code point outside XML's character range
 * writes U+FFFD.
 *
 * @param text - The text
 * @returns The escaped text
 *
 * @example
 * ```ts
 * escapeGoXML('a"b&c') // 'a&#34;b&amp;c'
 * ```
 */
export function escapeGoXML(text: string): string {
	const escapes: Readonly<Record<string, string>> = {
		'"': '&#34;',
		"'": '&#39;',
		'&': '&amp;',
		'<': '&lt;',
		'>': '&gt;',
		'\t': '&#x9;',
		'\n': '&#xA;',
		'\r': '&#xD;',
	}
	return Array.from(text, (character) => {
		const escape = escapes[character]
		if (escape !== undefined) return escape
		return matchesGoXMLCharacter(character.codePointAt(0) ?? 0)
			? character
			: String.fromCodePoint(0xfffd)
	}).join('')
}

/**
 * Checks whether a code point is in XML's character range, as Go's XML decoder admits it: tab, line
 * feed, carriage return, U+0020 to U+D7FF, U+E000 to U+FFFD, and U+10000 to U+10FFFF.
 *
 * @param code - The code point
 * @returns True if the decoder admits the code point; false otherwise
 *
 * @example
 * ```ts
 * matchesGoXMLCharacter(0x01) // false
 * ```
 */
export function matchesGoXMLCharacter(code: number): boolean {
	return (
		code === 0x09 ||
		code === 0x0a ||
		code === 0x0d ||
		(code >= 0x20 && code <= 0xd7ff) ||
		(code >= 0xe000 && code <= 0xfffd) ||
		(code >= 0x10000 && code <= 0x10ffff)
	)
}

/**
 * Escapes the character data between the elements Ollama's tool-call reader keeps, as its
 * `escapeTextNode` does: `&`, `<`, and `>` alone.
 *
 * @param text - The text
 * @returns The escaped text
 *
 * @example
 * ```ts
 * escapeToolText('a < b') // 'a &lt; b'
 * ```
 */
export function escapeToolText(text: string): string {
	return text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
}

/**
 * Decodes XML text as Go's strict XML decoder does: a carriage return and a carriage return with a
 * line feed read as a line feed, the five named entities and numeric character references read as
 * their characters, and any other `&` or a code point outside XML's range refuses with the `FORMAT`
 * code.
 *
 * @param text - Character data or an attribute value
 * @returns The decoded text
 *
 * @example
 * ```ts
 * decodeGoXML('a &amp; b\r\nc') // 'a & b\nc'
 * ```
 */
export function decodeGoXML(text: string): string {
	const entities: Readonly<Record<string, string>> = {
		'&lt;': '<',
		'&gt;': '>',
		'&amp;': '&',
		'&apos;': "'",
		'&quot;': '"',
	}
	const pieces = text
		.replace(/\r\n?/g, '\n')
		.split(/(&(?:#x[0-9a-fA-F]+|#[0-9]+|lt|gt|amp|apos|quot);)/)
	const decoded = pieces.map((piece, index) => {
		if (index % 2 === 0) {
			if (piece.includes('&')) throw buildToolXMLError('invalid character entity')
			return piece
		}
		const named = entities[piece]
		if (named !== undefined) return named
		const code = piece.startsWith('&#x')
			? Number.parseInt(piece.slice(3, -1), 16)
			: Number.parseInt(piece.slice(2, -1), 10)
		if (code > 0x10ffff) throw buildToolXMLError(`invalid character entity ${piece}`)
		return String.fromCodePoint(code >= 0xd800 && code <= 0xdfff ? 0xfffd : code)
	})
	const result = decoded.join('')
	const fault = Array.from(result).find(
		(character) => !matchesGoXMLCharacter(character.codePointAt(0) ?? 0),
	)
	if (fault !== undefined) {
		throw buildToolXMLError(
			`illegal character code U+${(fault.codePointAt(0) ?? 0).toString(16).toUpperCase().padStart(4, '0')}`,
		)
	}
	return result
}

/**
 * Builds the refusal of a tool call Go's XML decoder refuses, with the `FORMAT` code.
 *
 * @param reason - The decoder's reason
 * @returns The infer error, whose `context` holds `reason`
 *
 * @example
 * ```ts
 * buildToolXMLError('unexpected EOF') // a InferError with the FORMAT code
 * ```
 */
export function buildToolXMLError(reason: string): InferError {
	return new InferError(
		`A Qwen3.5 reply's tool call does not read as Ollama's XML decoder reads it: ${reason}.`,
		{ code: 'FORMAT', context: { reason } },
	)
}

/**
 * Advances the scan of a tool call's XML by one token, as Go's XML decoder unmarshals a `function`
 * element and its `parameter` children.
 *
 * @remarks
 * A token is character data or a `function` or `parameter` tag. Before the root, character data is
 * decoded and dropped, an end tag refuses, and a start tag other than `function` refuses. Inside
 * the root, a `parameter` child opens a parameter whose direct character data it collects, and
 * every other nested element is skipped whole. An end tag must close the innermost open element.
 * After the root closes, the scan reads nothing more. Each refusal carries the `FORMAT` code.
 *
 * @param scan - The scan so far
 * @param token - The next token
 * @returns The scan after the token
 *
 * @example
 * ```ts
 * scanToolXML(scan, '<function name="refund">') // the scan with its root open
 * ```
 */
export function scanToolXML(scan: ToolScan, token: string): ToolScan {
	if (scan.closed) return scan
	const tag = /^<(\/?)(function|parameter)(?:[\t\n\f\r ]+name="([^"]*)")?>$/.exec(token)
	if (tag === null) {
		const text = decodeGoXML(token)
		const open = scan.open
		return scan.stack.length === 2 && open !== undefined
			? { ...scan, open: [open[0], `${open[1]}${text}`] }
			: scan
	}
	const [, slash = '', element = '', raw] = tag
	if (slash === '/') {
		if (raw !== undefined) throw buildToolXMLError(`invalid characters between </${element} and >`)
		const top = scan.stack.at(-1)
		if (top === undefined) throw buildToolXMLError(`unexpected end element </${element}>`)
		if (top !== element) throw buildToolXMLError(`element <${top}> closed by </${element}>`)
		const stack = scan.stack.slice(0, -1)
		const open = scan.open
		const closing = stack.length === 1 && element === 'parameter' && open !== undefined
		return {
			stack,
			...(scan.name === undefined ? {} : { name: scan.name }),
			parameters: closing ? [...scan.parameters, open] : scan.parameters,
			...(closing || open === undefined ? {} : { open }),
			closed: stack.length === 0,
		}
	}
	if (raw?.includes('<') === true) throw buildToolXMLError('unescaped < inside quoted-attribute')
	const value = raw === undefined ? '' : decodeGoXML(raw)
	if (scan.stack.length === 0) {
		if (element !== 'function') {
			throw buildToolXMLError(`expected element type <function> but have <${element}>`)
		}
		return { ...scan, stack: [element], name: value }
	}
	const opening = scan.stack.length === 1 && element === 'parameter'
	return {
		...scan,
		stack: [...scan.stack, element],
		...(opening ? { open: [value, ''] as const } : {}),
	}
}

/**
 * Reads one tool call's text between `<tool_call>` and `</tool_call>` as Ollama's `parseToolCall`
 * does: its `<tag=value>` tags rewritten as XML elements, decoded as Go's XML decoder decodes them,
 * and each parameter typed by the tools' schema.
 *
 * @remarks
 * Each `<tag=value>` becomes `<tag name="value">` with the value escaped as `escapeGoXML` escapes
 * it, anywhere in the text. Character data between the `function` and `parameter` tags is escaped as
 * `escapeToolText` escapes it, and a `</function>` inside an open parameter is character data. Each
 * parameter's text loses one leading and one trailing line feed and is typed by `typeToolArgument`
 * with the types `collectToolTypes` finds. A repeated parameter keeps its first place and its last
 * value. A call the decoder refuses throws with the `FORMAT` code.
 *
 * @param text - The call's text
 * @param tools - The tools, as `buildGoTool` builds them
 * @returns The call's function name and its typed arguments, in reply order
 *
 * @example
 * ```ts
 * readToolCall('<function=refund>\n<parameter=order>\n7\n</parameter>\n</function>', []) // { name: 'refund', arguments: { order: '7' } }
 * ```
 */
export function readToolCall(
	text: string,
	tools: readonly GoObject[],
): Pick<NonNullable<ProviderResult['tools']>[number], 'name' | 'arguments'> {
	const transformed = text.replace(
		QWEN35_TAG_PATTERN,
		(_match, tag: string, value: string) => `<${tag} name="${escapeGoXML(value)}">`,
	)
	const elements = [...transformed.matchAll(QWEN35_ELEMENT_PATTERN)]
	const depths = elements.reduce<readonly number[]>((log, element) => {
		const before = log.at(-1) ?? 0
		const tag = element[0]
		const after = tag.startsWith('<parameter')
			? before + 1
			: tag === '</parameter>' && before > 0
				? before - 1
				: before
		return [...log, after]
	}, [])
	const ends = elements.map((element) => element.index + element[0].length)
	const markup = elements.flatMap((element, index) => {
		const start = index === 0 ? 0 : (ends[index - 1] ?? 0)
		const between = transformed.slice(start, element.index)
		const tag =
			element[0] === '</function>' && (depths[index] ?? 0) > 0
				? escapeToolText(element[0])
				: element[0]
		const kept = tag === element[0]
		const before = between.length > 0 ? [escapeToolText(between)] : []
		return kept ? [...before, tag] : [`${before.join('')}${tag}`]
	})
	const rest = transformed.slice(ends.at(-1) ?? 0)
	const tokens = [...markup, ...(rest.length > 0 ? [escapeToolText(rest)] : [])]
	const scan = tokens.reduce<ToolScan>((state, token) => scanToolXML(state, token), {
		stack: [],
		parameters: [],
		closed: false,
	})
	if (!scan.closed) {
		throw buildToolXMLError(scan.name === undefined ? 'EOF' : 'unexpected EOF')
	}
	const name = scan.name ?? ''
	return {
		name,
		arguments: Object.fromEntries(
			scan.parameters.map(([parameter, value]) => [
				parameter,
				typeToolArgument(
					value.replace(/^\n/, '').replace(/\n$/, ''),
					collectToolTypes(tools, name, parameter),
				),
			]),
		),
	}
}

/**
 * Generates a tool call's id as Ollama's `toolCallId` does: `call_` and 8 random characters of
 * lowercase letters and digits.
 *
 * @returns The id
 *
 * @example
 * ```ts
 * generateToolCallId() // 'call_' and 8 characters, such as 'call_k3v9q0ab'
 * ```
 */
export function generateToolCallId(): string {
	const random = crypto.getRandomValues(new Uint8Array(TOOL_ID_LENGTH))
	return `${TOOL_ID_PREFIX}${Array.from(random, (byte) => TOOL_ID_ALPHABET.charAt(byte % TOOL_ID_ALPHABET.length)).join('')}`
}

/**
 * Renders the image tags Ollama's server writes in a message's content for `_debug_render_only`
 * and its runner, as its `renderContentWithImageTags` does.
 *
 * @remarks
 * A content that already holds `[img-` is kept as it is. Otherwise each `[img]` placeholder, in
 * order, takes the next image's `[img-K]` tag, numbered from the message's offset, and the tags of the
 * images left over open the content, followed by a space when the content then starts with a code
 * point that is neither white space nor U+FFFD.
 *
 * @param content - The message's content
 * @param count - The message's image count
 * @param offset - The count of images in the messages before it
 * @returns The content with its image tags
 *
 * @example
 * ```ts
 * renderImageTags('What is this?', 1, 0) // '[img-0] What is this?'
 * ```
 */
export function renderImageTags(content: string, count: number, offset: number): string {
	if (count === 0 || content.includes('[img-')) return content
	const pieces = content.split('[img]')
	const replaced = Math.min(count, pieces.length - 1)
	const head = pieces
		.slice(0, replaced + 1)
		.map((piece, index) => (index === 0 ? piece : `[img-${offset + index - 1}]${piece}`))
		.join('')
	const body = [head, ...pieces.slice(replaced + 1)].join('[img]')
	const prefix = Array.from(
		{ length: count - replaced },
		(_, index) => `[img-${offset + replaced + index}]`,
	).join('')
	const first = body.codePointAt(0) ?? 0
	const lone = first >= 0xd800 && first <= 0xdfff
	const spaced =
		prefix.length > 0 && body !== '' && !lone && first !== 0xfffd && !matchesGoSpace(first)
	return `${prefix}${spaced ? ' ' : ''}${body}`
}

/**
 * Splits an assistant turn's reasoning from its content as Ollama's `qwen3.5` renderer does.
 *
 * @remarks
 * When the turn's think block is written and the message carries reasoning, the reasoning is that
 * text trimmed and the content is kept. Otherwise a content holding `</think>` splits at its first
 * copy: the reasoning is the text after the last `<think>` before it, or all the text before it,
 * trimmed, and the content is the text after it without its leading line feeds. Without `</think>`,
 * the reasoning is empty.
 *
 * @param content - The turn's trimmed content
 * @param thinking - The message's reasoning, or the empty string
 * @param block - If `true`, the turn's think block is written; if `false`, it is not
 * @returns The reasoning and the content
 *
 * @example
 * ```ts
 * splitQwen35Reasoning('<think>Late.</think>\n\nShips.', '', true) // ['Late.', 'Ships.']
 * ```
 */
export function splitQwen35Reasoning(
	content: string,
	thinking: string,
	block: boolean,
): readonly [reasoning: string, content: string] {
	if (block && thinking !== '') return [trimGoSpace(thinking), content]
	const index = content.indexOf(THINK_CLOSE)
	if (index === -1) return ['', content]
	const before = content.slice(0, index)
	const open = before.lastIndexOf(THINK_OPEN)
	const reasoning = open === -1 ? before : before.slice(open + THINK_OPEN.length)
	return [trimGoSpace(reasoning), content.slice(index + THINK_CLOSE.length).replace(/^\n+/, '')]
}

/**
 * Renders one tool call of an assistant turn as Ollama's `qwen3.5` renderer writes it: the
 * function's name, then each argument in order with its value as `renderGoValue` writes it.
 *
 * @remarks
 * An argument that is not a JSON value refuses with the `ARGUMENT` code.
 *
 * @param call - The tool call
 * @returns The call's text, from `<tool_call>` through `</tool_call>`
 *
 * @example
 * ```ts
 * renderToolCall({ id: 'c1', name: 'refund', arguments: { order: 7 } }) // '<tool_call>\n<function=refund>\n<parameter=order>\n7\n</parameter>\n</function>\n</tool_call>'
 * ```
 */
export function renderToolCall(call: NonNullable<Message['calls']>[number]): string {
	const parameters = Object.entries(call.arguments).map(([key, value]) => {
		if (!isJSONValue(value)) {
			throw new InferError(
				`A Qwen3.5 format writes JSON tool arguments; the argument ${quoteFaultText(key)} of the call ${quoteFaultText(call.id)} is not a JSON value.`,
				{ code: 'ARGUMENT', context: { call: call.id, argument: key } },
			)
		}
		return `<parameter=${key}>\n${renderGoValue(buildGoValue(value))}\n</parameter>\n`
	})
	return `${QWEN35_TOOL_OPEN}\n<function=${call.name}>\n${parameters.join('')}</function>\n${QWEN35_TOOL_CLOSE}`
}

/**
 * Renders a tool call argument as Ollama's `formatToolCallArgument` writes it: a string as it is,
 * `null` as `null`, an array or object as compact `json.Marshal` text, and any other value through
 * Go's `%v`.
 *
 * @remarks
 * Go decodes a JSON number into a 64-bit float, so `%v` writes 1,000,000 as `1e+06`, as
 * `renderGoFloat` writes it.
 *
 * @param value - The argument, as `buildGoValue` builds it
 * @returns The argument's text
 *
 * @example
 * ```ts
 * renderGoValue(1e6) // '1e+06'
 * renderGoValue('Paris') // 'Paris'
 * ```
 */
export function renderGoValue(value: GoValue): string {
	if (value === null) return 'null'
	if (isString(value)) return value
	if (isBoolean(value)) return String(value)
	if (isNumber(value)) return renderGoFloat(value)
	return renderGoJSON(value)
}

/**
 * Renders a conversation as Ollama 0.40.19's built-in `qwen3.5` renderer writes its prompt, for
 * `_debug_render_only` and for generation.
 *
 * @remarks
 * Every content is first given its image tags, as `renderImageTags` writes them, and trimmed with
 * `trimGoSpace`. With tools, the system turn holds `QWEN35_TOOL_PREAMBLE`, each tool's JSON on its
 * own line as `renderGoJSON` and `spaceGoJSON` write it, `QWEN35_TOOL_POSTAMBLE`, and a leading
 * system message's content after a blank line when it is not empty. Without tools, a leading system
 * message is its own turn, even when empty. A user turn, and a system turn after the first, is its
 * role and content. An assistant turn after the last user query writes its think block when thinking
 * is on, with its reasoning as `splitQwen35Reasoning` splits it, then its content and its tool
 * calls as `renderToolCall` writes them. The last user query is the last user message whose content
 * is not wrapped in `<tool_response>` tags. Consecutive tool messages share one user turn. A last
 * assistant message is a prefill, left open; otherwise the text ends by opening the assistant's turn,
 * with `<think>` and a line break when thinking is on and an empty think block when it is off.
 *
 * @param messages - The conversation, in order
 * @param tools - The tools the system turn advertises, as `buildGoTool` builds them
 * @param think - If `true`, thinking is on; if `false`, it is off
 * @returns The prompt text
 *
 * @example
 * ```ts
 * renderQwen35Prompt([{ id: 'm1', role: 'user', content: 'Hi' }], [], false)
 * // '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 * ```
 */
export function renderQwen35Prompt(
	messages: readonly Message[],
	tools: readonly GoObject[],
	think: boolean,
): string {
	const contents = messages.map((message, index) =>
		trimGoSpace(
			renderImageTags(
				message.content,
				message.images?.length ?? 0,
				messages.slice(0, index).reduce((sum, earlier) => sum + (earlier.images?.length ?? 0), 0),
			),
		),
	)
	const system = messages[0]?.role === 'system' ? (contents[0] ?? '') : undefined
	const head =
		tools.length > 0
			? `${QWEN35_TURN_OPEN}system\n${QWEN35_TOOL_PREAMBLE}${tools.map((tool) => `\n${spaceGoJSON(renderGoJSON(tool))}`).join('')}${QWEN35_TOOL_POSTAMBLE}${system === undefined || system === '' ? '' : `\n\n${system}`}${QWEN35_TURN_CLOSE}\n`
			: system === undefined
				? ''
				: `${QWEN35_TURN_OPEN}system\n${system}${QWEN35_TURN_CLOSE}\n`
	const found = messages.findLastIndex(
		(message, index) =>
			message.role === 'user' &&
			!(
				(contents[index] ?? '').startsWith(QWEN35_RESPONSE_OPEN) &&
				(contents[index] ?? '').endsWith(QWEN35_RESPONSE_CLOSE)
			),
	)
	const query = found === -1 ? messages.length - 1 : found
	const turns = messages.map((message, index) => {
		const content = contents[index] ?? ''
		const last = index === messages.length - 1
		const prefill = last && message.role === 'assistant'
		const opening =
			last && !prefill
				? `${QWEN35_TURN_OPEN}assistant\n${think ? '<think>\n' : '<think>\n\n</think>\n\n'}`
				: ''
		if (message.role === 'user' || (message.role === 'system' && index !== 0)) {
			return `${QWEN35_TURN_OPEN}${message.role}\n${content}${QWEN35_TURN_CLOSE}\n${opening}`
		}
		if (message.role === 'assistant') {
			const block = think && index > query
			const [reasoning, rest] = splitQwen35Reasoning(content, message.thinking ?? '', block)
			const body = block ? `<think>\n${reasoning}\n</think>\n\n${rest}` : rest
			const calls = (message.calls ?? []).map(
				(call, position) =>
					`${position === 0 ? (trimGoSpace(rest) === '' ? '' : '\n\n') : '\n'}${renderToolCall(call)}`,
			)
			return `${QWEN35_TURN_OPEN}assistant\n${body}${calls.join('')}${prefill ? '' : `${QWEN35_TURN_CLOSE}\n`}${opening}`
		}
		if (message.role === 'tool') {
			const first = index === 0 || messages[index - 1]?.role !== 'tool'
			const final = last || messages[index + 1]?.role !== 'tool'
			return `${first ? `${QWEN35_TURN_OPEN}user` : ''}\n${QWEN35_RESPONSE_OPEN}\n${content}\n${QWEN35_RESPONSE_CLOSE}${final ? `${QWEN35_TURN_CLOSE}\n` : ''}${opening}`
		}
		return opening
	})
	return `${head}${turns.join('')}`
}

/**
 * Subtracts the presence penalty from the logit of each token among the last `PRESENCE_WINDOW` ids,
 * as llama.cpp's penalty sampler does at the head of its chain.
 *
 * @remarks
 * Each distinct id in the window, once, takes the penalty off its logit in single precision, as
 * llama.cpp's `logit -= float(count > 0) * penalty_present` computes it. An id past the logits is
 * skipped. A penalty of 0 or an empty window returns the logits themselves; otherwise the result is
 * a copy, and the logits are never changed.
 *
 * @param logits - The next-token logits
 * @param tokens - The token ids the logits follow, prompt and draws
 * @param presence - The penalty
 * @returns The penalized logits
 *
 * @example
 * ```ts
 * penalizePresence(Float32Array.of(2, 1), [0], 1.5) // Float32Array [0.5, 1]
 * ```
 */
export function penalizePresence(
	logits: Float32Array,
	tokens: readonly number[],
	presence: number,
): Float32Array {
	if (presence === 0 || tokens.length === 0) return logits
	const window = new Set<number>()
	const start = Math.max(0, tokens.length - PRESENCE_WINDOW)
	for (let index = start; index < tokens.length; index += 1) {
		const id = tokens[index]
		if (id !== undefined) window.add(id)
	}
	const penalty = Math.fround(presence)
	const output = new Float32Array(logits)
	for (const id of window) {
		if (Number.isInteger(id) && id >= 0 && id < output.length) {
			output[id] = Math.fround((output[id] ?? 0) - penalty)
		}
	}
	return output
}

/**
 * Applies llama.cpp's recent-token repeat, frequency, and presence penalties over the last
 * `window` token ids, returning a fresh array when any penalty applies or `logits` unchanged
 * otherwise.
 *
 * @remarks
 * For each token id appearing `count` times in the trailing window: multiplicative `repeat` scales
 * non-positive logits by `repeat` and divides positive logits by `repeat`; `frequency` subtracts
 * `count * frequency`; `presence` subtracts `presence`, each rounded to single precision. A
 * `window` of `0`, an empty token list, or neutral penalties (`repeat === 1`, `frequency === 0`,
 * `presence === 0`) returns `logits` unchanged.
 *
 * @param logits - The next-token logits
 * @param tokens - The token ids the logits follow, prompt and draws
 * @param options - The `presence`, `frequency`, `repeat`, and `window` penalty settings
 * @returns The penalized logits
 *
 * @example
 * ```ts
 * penalizeLogits(Float32Array.of(2, 1), [0, 0], { frequency: 0.5 }) // Float32Array [1, 1]
 * ```
 */
export function penalizeLogits(
	logits: Float32Array,
	tokens: readonly number[],
	options: Pick<SamplerOptions, 'presence' | 'frequency' | 'repeat' | 'window'>,
): Float32Array {
	const presence = options.presence ?? 0
	const frequency = options.frequency ?? 0
	const repeat = options.repeat ?? 1
	const window = options.window ?? PRESENCE_WINDOW
	if (window === 0 || tokens.length === 0 || (presence === 0 && frequency === 0 && repeat === 1)) {
		return logits
	}
	const counts = new Map<number, number>()
	const start = Math.max(0, tokens.length - window)
	for (let index = start; index < tokens.length; index += 1) {
		const id = tokens[index]
		if (id !== undefined && Number.isInteger(id) && id >= 0 && id < logits.length) {
			counts.set(id, (counts.get(id) ?? 0) + 1)
		}
	}
	if (counts.size === 0) return logits
	const presence32 = Math.fround(presence)
	const frequency32 = Math.fround(frequency)
	const repeat32 = Math.fround(repeat)
	const output = new Float32Array(logits)
	for (const [id, count] of counts) {
		const raw = output[id] ?? 0
		const repeated =
			repeat === 1 ? raw : raw <= 0 ? Math.fround(raw * repeat32) : Math.fround(raw / repeat32)
		const frequent =
			frequency === 0 ? repeated : Math.fround(repeated - Math.fround(count * frequency32))
		output[id] = presence === 0 ? frequent : Math.fround(frequent - presence32)
	}
	return output
}

/**
 * Adds token-id logit biases on a fresh copy of `logits`, setting `-Infinity` biases directly and
 * skipping out-of-range token ids, or returns `logits` unchanged when `bias` is empty.
 *
 * @param logits - The next-token logits
 * @param bias - Map of token id to finite bias or `-Infinity`
 * @returns The biased logits
 *
 * @example
 * ```ts
 * biasLogits(Float32Array.of(1, 2), { 1: -Infinity }) // Float32Array [1, -Infinity]
 * ```
 */
export function biasLogits(
	logits: Float32Array,
	bias: Readonly<Record<number, number>>,
): Float32Array {
	const entries = Object.entries(bias)
	if (entries.length === 0) return logits
	const output = new Float32Array(logits)
	for (const [key, delta] of entries) {
		const id = Number(key)
		if (Number.isInteger(id) && id >= 0 && id < output.length) {
			output[id] =
				delta === Number.NEGATIVE_INFINITY
					? Number.NEGATIVE_INFINITY
					: Math.fround((output[id] ?? 0) + Math.fround(delta))
		}
	}
	return output
}

/**
 * Builds the infer error a JPEG decode raises, with the `FORMAT` code.
 *
 * @param message - What the file holds and what the decoder reads instead, after "The JPEG file"
 * @param context - Structured detail, such as the byte offset
 * @returns The error
 *
 * @example
 * ```ts
 * buildJPEGError('opens with no start-of-image marker', { offset: 0 }).code // 'FORMAT'
 * ```
 */
export function buildJPEGError(message: string, context: InferErrorContext): InferError {
	return new InferError(`The JPEG file ${message}.`, { code: 'FORMAT', context })
}

/**
 * Reads one byte of a JPEG file as `stb_image` reads memory: 0 at or past the end, where the offset
 * stays (`stbi__get8`, `stb_image.h` 2.32).
 *
 * @param bytes - The file's bytes
 * @param offset - The byte's offset
 * @returns The byte and the offset after it
 *
 * @example
 * ```ts
 * readJPEGByte(Uint8Array.of(255), 0) // [255, 1]
 * readJPEGByte(Uint8Array.of(255), 1) // [0, 1]
 * ```
 */
export function readJPEGByte(
	bytes: Uint8Array,
	offset: number,
): readonly [value: number, offset: number] {
	return offset < bytes.length ? [bytes[offset] ?? 0, offset + 1] : [0, offset]
}

/**
 * Reads a big-endian 16-bit word of a JPEG file, each byte as `readJPEGByte` reads it
 * (`stbi__get16be`).
 *
 * @param bytes - The file's bytes
 * @param offset - The word's offset
 * @returns The word and the offset after it
 *
 * @example
 * ```ts
 * readJPEGWord(Uint8Array.of(1, 2), 0) // [258, 2]
 * ```
 */
export function readJPEGWord(
	bytes: Uint8Array,
	offset: number,
): readonly [value: number, offset: number] {
	const [high, middle] = readJPEGByte(bytes, offset)
	const [low, end] = readJPEGByte(bytes, middle)
	return [high * 256 + low, end]
}

/**
 * Reads a run of a JPEG file's bytes, each as `readJPEGByte` reads it: 0 past the end, where the
 * offset stops.
 *
 * @param bytes - The file's bytes
 * @param offset - The run's offset
 * @param count - The number of bytes
 * @returns The bytes and the offset after them
 *
 * @example
 * ```ts
 * readJPEGBytes(Uint8Array.of(7, 8), 1, 3) // [Uint8Array [8, 0, 0], 2]
 * ```
 */
export function readJPEGBytes(
	bytes: Uint8Array,
	offset: number,
	count: number,
): readonly [values: Uint8Array, offset: number] {
	const values = Uint8Array.from({ length: count }, (_, index) => bytes[offset + index] ?? 0)
	return [values, offset >= bytes.length ? offset : Math.min(offset + count, bytes.length)]
}

/**
 * Returns the offset of the first byte at or after `offset` that is not a `0xff` fill byte, as
 * `stb_image`'s fill loops reach it.
 *
 * @param bytes - The file's bytes
 * @param offset - Where the fill bytes start
 * @returns The offset of the first other byte, or the end of the file
 *
 * @example
 * ```ts
 * findJPEGFill(Uint8Array.of(255, 255, 217), 0) // 2
 * ```
 */
export function findJPEGFill(bytes: Uint8Array, offset: number): number {
	for (let index = offset; index < bytes.length; index += 1) {
		if (bytes[index] !== 0xff) return index
	}
	return Math.max(offset, bytes.length)
}

/**
 * Returns the code of the first marker at or after `offset` and the offset after it, passing
 * entropy-coded bytes, stuffed zeros, and fill bytes, as `stbi__skip_jpeg_junk_at_end` reads them
 * (`stb_image.h` 2.32, lines 3456 to 3476).
 *
 * @param bytes - The file's bytes
 * @param offset - Where the search starts
 * @returns The marker's code and the offset after it, or undefined and the end of the file
 *
 * @example
 * ```ts
 * findJPEGMarker(Uint8Array.of(3, 255, 0, 255, 217), 0) // [217, 5]
 * ```
 */
export function findJPEGMarker(
	bytes: Uint8Array,
	offset: number,
): readonly [marker: number | undefined, offset: number] {
	for (let index = offset; index + 1 < bytes.length; index += 1) {
		const code = bytes[index + 1] ?? 0
		if (bytes[index] === 0xff && code !== 0 && code !== 0xff) return [code, index + 2]
	}
	return [undefined, Math.max(offset, bytes.length)]
}

/**
 * Reads the marker at `offset`, or returns the one an entropy decoder met, as `stbi__get_marker`
 * does (`stb_image.h` 2.32, lines 2980 to 2989).
 *
 * @remarks
 * A byte other than `0xff` opens no marker: the result is undefined, one byte on. Fill bytes after
 * the `0xff` are passed, and the next byte is the marker's code, 0 included.
 *
 * @param bytes - The file's bytes
 * @param offset - Where the marker opens
 * @param pending - A marker the entropy decoder met, or undefined
 * @returns The marker's code, or undefined, and the offset after it
 *
 * @example
 * ```ts
 * readJPEGMarker(Uint8Array.of(255, 216), 0, undefined) // [216, 2]
 * ```
 */
export function readJPEGMarker(
	bytes: Uint8Array,
	offset: number,
	pending: number | undefined,
): readonly [marker: number | undefined, offset: number] {
	if (pending !== undefined) return [pending, offset]
	const [lead, after] = readJPEGByte(bytes, offset)
	if (lead !== 0xff) return [undefined, after]
	return readJPEGByte(bytes, findJPEGFill(bytes, after))
}

/**
 * Reads markers from `offset` until one opens, passing bytes that open none, as
 * `stbi__decode_jpeg_header` does between segments before the frame (`stb_image.h` 2.32, lines
 * 3444 to 3449).
 *
 * @remarks
 * Thrown with the `FORMAT` code when the file ends first.
 *
 * @param bytes - The file's bytes
 * @param offset - Where the search starts
 * @returns The marker's code and the offset after it
 *
 * @example
 * ```ts
 * seekJPEGMarker(Uint8Array.of(0, 0, 255, 219), 0) // [219, 4]
 * ```
 */
export function seekJPEGMarker(
	bytes: Uint8Array,
	offset: number,
): readonly [marker: number, offset: number] {
	let position = offset
	for (let step = 0; step <= bytes.length; step += 1) {
		const [marker, after] = readJPEGMarker(bytes, position, undefined)
		if (marker !== undefined) return [marker, after]
		if (after >= bytes.length) break
		position = after
	}
	throw buildJPEGError('ends before its start-of-frame marker', { offset: position })
}

/**
 * Checks whether a marker is one of the eight restart markers, as `STBI__RESTART` does.
 *
 * @param marker - The marker's code, or undefined
 * @returns True if the marker is a restart marker; false otherwise
 *
 * @example
 * ```ts
 * matchesJPEGRestart(0xd3) // true
 * matchesJPEGRestart(0xd9) // false
 * ```
 */
export function matchesJPEGRestart(marker: number | undefined): boolean {
	return (
		marker !== undefined && marker >= JPEG_MARKERS.restart && marker <= JPEG_MARKERS.restart + 7
	)
}

/**
 * Checks whether the product of two integers fits a signed 16-bit value, as
 * `stbi__mul2shorts_valid` checks it (`stb_image.h` 2.32), C's truncating division included.
 *
 * @param left - The first factor
 * @param right - The second factor
 * @returns True if the product fits; false otherwise
 *
 * @example
 * ```ts
 * matchesJPEGShort(4096, 8) // true
 * matchesJPEGShort(4096, 9) // false
 * ```
 */
export function matchesJPEGShort(left: number, right: number): boolean {
	if (right === 0 || right === -1) return true
	if (left >= 0 === right >= 0) return left <= Math.trunc(32_767 / right)
	if (right < 0) return left <= Math.trunc(-32_768 / right)
	return left >= Math.trunc(-32_768 / right)
}

/**
 * Builds one JPEG Huffman table from its code counts and symbol values, as `stbi__build_huffman`
 * and `stbi__build_fast_ac` build it (`stb_image.h` 2.32, lines 2065 to 2135).
 *
 * @remarks
 * Thrown with the `FORMAT` code when the counts hold more than 256 symbols, or when a length's codes
 * overflow its bits.
 *
 * @param counts - The number of codes of each length from 1 to 16
 * @param values - The symbols' values, in code order
 * @returns The table
 *
 * @example
 * ```ts
 * const table = buildJPEGHuffman([0, 2], Uint8Array.of(3, 4))
 * table.codes.subarray(0, 2) // Uint16Array [0, 1]
 * table.fast[0] // 0, the index of the code 00 that opens 000000000
 * ```
 */
export function buildJPEGHuffman(counts: readonly number[], values: Uint8Array): JPEGHuffman {
	const total = counts.reduce((sum, count) => sum + count, 0)
	if (total > 256) {
		throw buildJPEGError(`defines a Huffman table of ${total} symbols; a table holds at most 256`, {
			total,
		})
	}
	const lengths = new Uint8Array(257)
	const codes = new Uint16Array(256)
	const limits = new Uint32Array(18)
	const offsets = new Int32Array(17)
	let index = 0
	let code = 0
	for (let length = 1; length <= 16; length += 1) {
		const count = counts[length - 1] ?? 0
		offsets[length] = index - code
		lengths.fill(length, index, index + count)
		for (let symbol = 0; symbol < count; symbol += 1) codes[index + symbol] = code + symbol
		if (count > 0 && code + count - 1 >= 2 ** length) {
			throw buildJPEGError(`defines a Huffman table whose ${length}-bit codes overflow`, { length })
		}
		index += count
		limits[length] = (code + count) * 2 ** (16 - length)
		code = (code + count) * 2
	}
	limits[17] = 0xffffffff
	const fast = new Uint8Array(1 << JPEG_FAST_BITS).fill(255)
	for (let symbol = 0; symbol < index; symbol += 1) {
		const length = lengths[symbol] ?? 0
		const start = (codes[symbol] ?? 0) << (JPEG_FAST_BITS - length)
		if (length <= JPEG_FAST_BITS) fast.fill(symbol, start, start + (1 << (JPEG_FAST_BITS - length)))
	}
	const stored = new Uint8Array(256)
	stored.set(values.subarray(0, 256))
	const combined = new Int16Array(1 << JPEG_FAST_BITS)
	for (let prefix = 0; prefix < combined.length; prefix += 1) {
		const symbol = fast[prefix] ?? 255
		const pair = stored[symbol] ?? 0
		const length = lengths[symbol] ?? 0
		const magnitude = pair & 15
		const raw = ((prefix << length) & ((1 << JPEG_FAST_BITS) - 1)) >> (JPEG_FAST_BITS - magnitude)
		const value = raw < 1 << (magnitude - 1) ? raw - (1 << magnitude) + 1 : raw
		const fits = symbol < 255 && magnitude !== 0 && length + magnitude <= JPEG_FAST_BITS
		if (fits && value >= -128 && value <= 127) {
			combined[prefix] = value * 256 + ((pair >> 4) & 15) * 16 + length + magnitude
		}
	}
	return { fast, codes, lengths, values: stored, limits, offsets, combined }
}

/**
 * Fills a JPEG entropy decoder's bit buffer past 24 bits, as `stbi__grow_buffer_unsafe` does
 * (`stb_image.h` 2.32, lines 2137 to 2153).
 *
 * @remarks
 * A `0xff` byte followed by zero is a stuffed `0xff`; followed by fill bytes and a nonzero code, it
 * is a marker, which the buffer keeps and stops at, adding no bits. After a marker the buffer fills
 * with zero bytes.
 *
 * @param bytes - The file's bytes
 * @param bits - The buffer
 * @returns The filled buffer
 *
 * @example
 * ```ts
 * const bits = { offset: 0, buffer: 0, count: 0, marker: undefined, ended: false }
 * fillJPEGBits(Uint8Array.of(0xab, 0xcd, 0xef, 0x12), bits).count // 32
 * ```
 */
export function fillJPEGBits(bytes: Uint8Array, bits: JPEGBits): JPEGBits {
	let offset = bits.offset
	let buffer = bits.buffer
	let count = bits.count
	for (let step = 0; step < 8; step += 1) {
		const [byte, after] = bits.ended ? [0, offset] : readJPEGByte(bytes, offset)
		const [code, next] =
			byte === 0xff ? readJPEGByte(bytes, findJPEGFill(bytes, after)) : [0, after]
		if (code !== 0) return { offset: next, buffer, count, marker: code, ended: true }
		offset = next
		buffer = (buffer | (byte << (24 - count))) >>> 0
		count += 8
		if (count > 24) break
	}
	return { offset, buffer, count, marker: bits.marker, ended: bits.ended }
}

/**
 * Decodes one Huffman symbol from a JPEG entropy decoder's bit buffer, as `stbi__jpeg_huff_decode`
 * does (`stb_image.h` 2.32, lines 2159 to 2208).
 *
 * @remarks
 * A symbol of 0 comes from an undefined table, which reads no bits, as `stb_image`'s zeroed table
 * does. A code the table does not hold, or that runs past the buffered bits, returns -1.
 *
 * @param bytes - The file's bytes
 * @param bits - The buffer
 * @param table - The Huffman table, or undefined
 * @returns The symbol, or -1, and the buffer after it
 *
 * @example
 * ```ts
 * const table = buildJPEGHuffman([0, 2], Uint8Array.of(3, 4))
 * const bits = { offset: 0, buffer: 0, count: 0, marker: undefined, ended: false }
 * decodeHuffman(Uint8Array.of(0x40, 0, 0, 0), bits, table)[0] // 4, the value of the code 01
 * ```
 */
export function decodeHuffman(
	bytes: Uint8Array,
	bits: JPEGBits,
	table: JPEGHuffman | undefined,
): readonly [symbol: number, bits: JPEGBits] {
	const filled = bits.count < 16 ? fillJPEGBits(bytes, bits) : bits
	if (table === undefined) return [0, filled]
	const symbol = table.fast[filled.buffer >>> (32 - JPEG_FAST_BITS)] ?? 255
	if (symbol < 255) {
		const length = table.lengths[symbol] ?? 0
		if (length > filled.count) return [-1, filled]
		const buffer = (filled.buffer << length) >>> 0
		return [table.values[symbol] ?? 0, { ...filled, buffer, count: filled.count - length }]
	}
	const prefix = filled.buffer >>> 16
	let length = 17
	for (let candidate = JPEG_FAST_BITS + 1; candidate < 17; candidate += 1) {
		if (prefix < (table.limits[candidate] ?? 0)) {
			length = candidate
			break
		}
	}
	if (length === 17) return [-1, { ...filled, count: filled.count - 16 }]
	if (length > filled.count) return [-1, filled]
	const index = (filled.buffer >>> (32 - length)) + (table.offsets[length] ?? 0)
	if (index < 0 || index >= 256) return [-1, filled]
	const buffer = (filled.buffer << length) >>> 0
	return [table.values[index] ?? 0, { ...filled, buffer, count: filled.count - length }]
}

/**
 * Reads `count` unsigned bits from a JPEG entropy decoder's bit buffer, as `stbi__jpeg_get_bits`
 * does (`stb_image.h` 2.32, lines 2231 to 2241): 0 when the stream has run out.
 *
 * @param bytes - The file's bytes
 * @param bits - The buffer
 * @param count - The number of bits, from 0 to 16
 * @returns The bits' value and the buffer after them
 *
 * @example
 * ```ts
 * const bits = { offset: 0, buffer: 0, count: 0, marker: undefined, ended: false }
 * readJPEGBits(Uint8Array.of(0xa0, 0, 0, 0), bits, 3)[0] // 5
 * ```
 */
export function readJPEGBits(
	bytes: Uint8Array,
	bits: JPEGBits,
	count: number,
): readonly [value: number, bits: JPEGBits] {
	const filled = bits.count < count ? fillJPEGBits(bytes, bits) : bits
	if (filled.count < count) return [0, filled]
	const rotated = ((filled.buffer << count) | (filled.buffer >>> (-count & 31))) >>> 0
	const mask = (1 << count) - 1
	const buffer = (rotated & ~mask) >>> 0
	return [rotated & mask, { ...filled, buffer, count: filled.count - count }]
}

/**
 * Reads `count` bits from a JPEG entropy decoder's bit buffer and extends them to a signed
 * coefficient, as `stbi__extend_receive` does (`stb_image.h` 2.32, lines 2215 to 2228): a value whose
 * first bit is 0 is negative.
 *
 * @param bytes - The file's bytes
 * @param bits - The buffer
 * @param count - The number of bits, from 1 to 15
 * @returns The coefficient and the buffer after it
 *
 * @example
 * ```ts
 * const bits = { offset: 0, buffer: 0, count: 0, marker: undefined, ended: false }
 * receiveJPEGBits(Uint8Array.of(0x40, 0, 0, 0), bits, 3)[0] // -5, from the bits 010
 * ```
 */
export function receiveJPEGBits(
	bytes: Uint8Array,
	bits: JPEGBits,
	count: number,
): readonly [value: number, bits: JPEGBits] {
	const filled = bits.count < count ? fillJPEGBits(bytes, bits) : bits
	if (filled.count < count) return [0, filled]
	const [value, after] = readJPEGBits(bytes, filled, count)
	return [filled.buffer >>> 31 === 1 ? value : value + 1 - (1 << count), after]
}

/**
 * Reads one bit from a JPEG entropy decoder's bit buffer, as `stbi__jpeg_get_bit` does
 * (`stb_image.h` 2.32, lines 2243 to 2252): unset when the stream has run out.
 *
 * @param bytes - The file's bytes
 * @param bits - The buffer
 * @returns True if the bit is set, false otherwise, and the buffer after it
 *
 * @example
 * ```ts
 * const bits = { offset: 0, buffer: 0, count: 0, marker: undefined, ended: false }
 * readJPEGBit(Uint8Array.of(0x80, 0, 0, 0), bits)[0] // true
 * ```
 */
export function readJPEGBit(
	bytes: Uint8Array,
	bits: JPEGBits,
): readonly [set: boolean, bits: JPEGBits] {
	const filled = bits.count < 1 ? fillJPEGBits(bytes, bits) : bits
	if (filled.count < 1) return [false, filled]
	const buffer = (filled.buffer << 1) >>> 0
	return [filled.buffer >>> 31 === 1, { ...filled, buffer, count: filled.count - 1 }]
}

/**
 * Decodes one block of a sequential JPEG scan into dequantized coefficients in natural order, as
 * `stbi__jpeg_decode_block` does (`stb_image.h` 2.32, lines 2272 to 2325).
 *
 * @remarks
 * Each coefficient is the product of its value and its quantization step, kept to 16 bits as C's
 * `short` keeps it. Thrown with the `FORMAT` code on a code no table holds, a DC sum past 32 bits,
 * or a dequantized DC value past 16 bits.
 *
 * @param bytes - The file's bytes
 * @param bits - The entropy decoder's buffer
 * @param dc - The DC Huffman table, or undefined
 * @param ac - The AC Huffman table, or undefined
 * @param prediction - The component's DC prediction
 * @param quantizer - The component's quantization table, or undefined for zeros
 * @returns The block, the buffer after it, and the component's next DC prediction
 *
 * @example
 * ```ts
 * const [block, , prediction] = decodeJPEGBlock(bytes, bits, dc, ac, 0, quantizer)
 * block.length // 64
 * ```
 */
export function decodeJPEGBlock(
	bytes: Uint8Array,
	bits: JPEGBits,
	dc: JPEGHuffman | undefined,
	ac: JPEGHuffman | undefined,
	prediction: number,
	quantizer: Uint16Array | undefined,
): readonly [block: Int16Array, bits: JPEGBits, prediction: number] {
	const [size, coded] = decodeHuffman(bytes, bits.count < 16 ? fillJPEGBits(bytes, bits) : bits, dc)
	if (size < 0 || size > 15) {
		throw buildJPEGError('holds a DC code its Huffman table does not define', {
			offset: coded.offset,
		})
	}
	const [difference, received] = size === 0 ? [0, coded] : receiveJPEGBits(bytes, coded, size)
	const value = prediction + difference
	const scale = quantizer?.[0] ?? 0
	if ((value | 0) !== value || !matchesJPEGShort(value, scale)) {
		throw buildJPEGError(`holds a DC value of ${value}, which overflows`, {
			offset: received.offset,
			value,
		})
	}
	const block = new Int16Array(64)
	block[0] = value * scale
	let position = 1
	let state = received
	for (let step = 0; step < 64; step += 1) {
		const ready = state.count < 16 ? fillJPEGBits(bytes, state) : state
		const fast = ac?.combined[ready.buffer >>> (32 - JPEG_FAST_BITS)] ?? 0
		const [symbol, decoded] = fast === 0 ? decodeHuffman(bytes, ready, ac) : [0, ready]
		if (symbol < 0) {
			throw buildJPEGError('holds an AC code its Huffman table does not define', {
				offset: ready.offset,
			})
		}
		if (fast !== 0) {
			const length = fast & 15
			if (length > ready.count) {
				throw buildJPEGError('ends inside an AC code', { offset: ready.offset })
			}
			const zig = JPEG_ZIGZAG[position + ((fast >> 4) & 15)] ?? 63
			block[zig] = (fast >> 8) * (quantizer?.[zig] ?? 0)
			position += ((fast >> 4) & 15) + 1
			state = { ...ready, buffer: (ready.buffer << length) >>> 0, count: ready.count - length }
		} else if ((symbol & 15) === 0) {
			state = decoded
			if (symbol !== 0xf0) break
			position += 16
		} else {
			const zig = JPEG_ZIGZAG[position + (symbol >> 4)] ?? 63
			const [coefficient, after] = receiveJPEGBits(bytes, decoded, symbol & 15)
			block[zig] = coefficient * (quantizer?.[zig] ?? 0)
			position += (symbol >> 4) + 1
			state = after
		}
		if (position >= 64) break
	}
	return [block, state, value]
}

/**
 * Decodes one block's DC coefficient in a progressive JPEG scan, the first pass or a refinement, as
 * `stbi__jpeg_decode_block_prog_dc` does (`stb_image.h` 2.32, lines 2327 to 2352).
 *
 * @remarks
 * Thrown with the `FORMAT` code when the scan codes AC positions too, on a code no table holds, and
 * on a DC value that overflows.
 *
 * @param bytes - The file's bytes
 * @param bits - The entropy decoder's buffer
 * @param previous - The block's coefficients before the scan
 * @param table - The DC Huffman table, or undefined
 * @param prediction - The component's DC prediction
 * @param scan - The scan
 * @returns The block, the buffer after it, and the component's next DC prediction
 *
 * @example
 * ```ts
 * const [block] = decodeJPEGDC(bytes, bits, new Int16Array(64), table, 0, scan)
 * block.length // 64
 * ```
 */
export function decodeJPEGDC(
	bytes: Uint8Array,
	bits: JPEGBits,
	previous: Int16Array,
	table: JPEGHuffman | undefined,
	prediction: number,
	scan: JPEGScan,
): readonly [block: Int16Array, bits: JPEGBits, prediction: number] {
	if (scan.end !== 0) {
		throw buildJPEGError('codes DC and AC coefficients in one progressive scan', {
			offset: bits.offset,
			end: scan.end,
		})
	}
	const filled = bits.count < 16 ? fillJPEGBits(bytes, bits) : bits
	const block = previous.slice()
	if (scan.high !== 0) {
		const [set, after] = readJPEGBit(bytes, filled)
		if (set) block[0] = (block[0] ?? 0) + (1 << scan.low)
		return [block, after, prediction]
	}
	const [size, coded] = decodeHuffman(bytes, filled, table)
	if (size < 0 || size > 15) {
		throw buildJPEGError('holds a DC code its Huffman table does not define', {
			offset: filled.offset,
		})
	}
	const [difference, received] = size === 0 ? [0, coded] : receiveJPEGBits(bytes, coded, size)
	const value = prediction + difference
	if ((value | 0) !== value || !matchesJPEGShort(value, 1 << scan.low)) {
		throw buildJPEGError(`holds a DC value of ${value}, which overflows`, {
			offset: received.offset,
			value,
		})
	}
	block[0] = value * (1 << scan.low)
	return [block, received, value]
}

/**
 * Decodes one block's first pass over a band of AC coefficients in a progressive JPEG scan, as
 * `stbi__jpeg_decode_block_prog_ac` does when `succ_high` is 0 (`stb_image.h` 2.32, lines 2356 to
 * 2404).
 *
 * @remarks
 * A block inside an end-of-band run only shortens the run. Thrown with the `FORMAT` code when the
 * scan codes the DC position, or on a code no table holds.
 *
 * @param bytes - The file's bytes
 * @param bits - The entropy decoder's buffer
 * @param previous - The block's coefficients before the scan
 * @param table - The AC Huffman table, or undefined
 * @param run - The blocks left in the end-of-band run
 * @param scan - The scan
 * @returns The block, the buffer after it, and the blocks left in the run
 *
 * @example
 * ```ts
 * decodeJPEGAC(bytes, bits, block, table, 3, scan)[2] // 2
 * ```
 */
export function decodeJPEGAC(
	bytes: Uint8Array,
	bits: JPEGBits,
	previous: Int16Array,
	table: JPEGHuffman | undefined,
	run: number,
	scan: JPEGScan,
): readonly [block: Int16Array, bits: JPEGBits, run: number] {
	if (scan.start === 0) {
		throw buildJPEGError('codes DC and AC coefficients in one progressive scan', {
			offset: bits.offset,
		})
	}
	if (run > 0) return [previous, bits, run - 1]
	const block = previous.slice()
	let position = scan.start
	let state = bits
	let left = 0
	for (let step = 0; step < 64; step += 1) {
		const ready = state.count < 16 ? fillJPEGBits(bytes, state) : state
		const fast = table?.combined[ready.buffer >>> (32 - JPEG_FAST_BITS)] ?? 0
		const [symbol, decoded] = fast === 0 ? decodeHuffman(bytes, ready, table) : [0, ready]
		if (symbol < 0) {
			throw buildJPEGError('holds an AC code its Huffman table does not define', {
				offset: ready.offset,
			})
		}
		if (fast !== 0) {
			const length = fast & 15
			if (length > ready.count) {
				throw buildJPEGError('ends inside an AC code', { offset: ready.offset })
			}
			const zig = JPEG_ZIGZAG[position + ((fast >> 4) & 15)] ?? 63
			block[zig] = (fast >> 8) * (1 << scan.low)
			position += ((fast >> 4) & 15) + 1
			state = { ...ready, buffer: (ready.buffer << length) >>> 0, count: ready.count - length }
		} else if ((symbol & 15) === 0 && symbol >> 4 < 15) {
			const zeros = symbol >> 4
			const [extra, after] = zeros === 0 ? [0, decoded] : readJPEGBits(bytes, decoded, zeros)
			left = (1 << zeros) + extra - 1
			state = after
			break
		} else if ((symbol & 15) === 0) {
			position += 16
			state = decoded
		} else {
			const zig = JPEG_ZIGZAG[position + (symbol >> 4)] ?? 63
			const [coefficient, after] = receiveJPEGBits(bytes, decoded, symbol & 15)
			block[zig] = coefficient * (1 << scan.low)
			position += (symbol >> 4) + 1
			state = after
		}
		if (position > scan.end) break
	}
	return [block, state, left]
}

/**
 * Decodes one block's refinement pass over a band of AC coefficients in a progressive JPEG scan, as
 * `stbi__jpeg_decode_block_prog_ac` does when `succ_high` is not 0 (`stb_image.h` 2.32, lines 2405
 * to 2473).
 *
 * @remarks
 * Each nonzero coefficient in the band reads one correction bit, which moves it away from zero by
 * the pass's bit when that bit is unset in it; each coded symbol places one new coefficient of that
 * bit's size after its run of zeros. Thrown with the `FORMAT` code when the scan codes the DC
 * position, or on a code no table holds or that codes a size other than 1.
 *
 * @param bytes - The file's bytes
 * @param bits - The entropy decoder's buffer
 * @param previous - The block's coefficients before the scan
 * @param table - The AC Huffman table, or undefined
 * @param run - The blocks left in the end-of-band run
 * @param scan - The scan
 * @returns The block, the buffer after it, and the blocks left in the run
 *
 * @example
 * ```ts
 * refineJPEGAC(bytes, bits, block, table, 0, scan)[0].length // 64
 * ```
 */
export function refineJPEGAC(
	bytes: Uint8Array,
	bits: JPEGBits,
	previous: Int16Array,
	table: JPEGHuffman | undefined,
	run: number,
	scan: JPEGScan,
): readonly [block: Int16Array, bits: JPEGBits, run: number] {
	if (scan.start === 0) {
		throw buildJPEGError('codes DC and AC coefficients in one progressive scan', {
			offset: bits.offset,
		})
	}
	const bit = 1 << scan.low
	const block = previous.slice()
	let position = scan.start
	let state = bits
	let left = run > 0 ? run - 1 : 0
	for (let step = 0; step < 64; step += 1) {
		const [symbol, decoded] = run > 0 ? [0, state] : decodeHuffman(bytes, state, table)
		if (symbol < 0 || ((symbol & 15) !== 0 && (symbol & 15) !== 1)) {
			throw buildJPEGError('holds an AC refinement code its Huffman table does not define', {
				offset: state.offset,
			})
		}
		const ending = run === 0 && (symbol & 15) === 0 && symbol >> 4 < 15
		const zeros = symbol >> 4
		const [extra, counted] =
			ending && zeros > 0 ? readJPEGBits(bytes, decoded, zeros) : [0, decoded]
		const [sign, signed] = (symbol & 15) === 1 ? readJPEGBit(bytes, counted) : [false, counted]
		const value = (symbol & 15) === 1 ? (sign ? bit : -bit) : 0
		const skips = run > 0 || ending ? 64 : zeros
		if (ending) left = (1 << zeros) - 1 + extra
		let skipped = skips
		let inner = signed
		let reached = position
		for (let index = position; index <= scan.end; index += 1) {
			const zig = JPEG_ZIGZAG[index] ?? 63
			const coefficient = block[zig] ?? 0
			reached = index + 1
			if (coefficient !== 0) {
				const [set, after] = readJPEGBit(bytes, inner)
				inner = after
				if (set && (coefficient & bit) === 0) {
					block[zig] = coefficient > 0 ? coefficient + bit : coefficient - bit
				}
			} else if (skipped === 0) {
				block[zig] = value
				break
			} else skipped -= 1
		}
		position = reached
		state = inner
		if (position > scan.end) break
	}
	return [block, state, left]
}

/**
 * Collects the blocks of one interleaved unit of a JPEG scan, in coded order: each block's frame
 * component, its scan position, and its column and row within the component's part of the unit.
 *
 * @param frame - The frame
 * @param scan - The scan
 * @returns The unit's blocks
 *
 * @example
 * ```ts
 * collectJPEGUnit(frame, scan).length // 6 for 4:2:0
 * ```
 */
export function collectJPEGUnit(
	frame: JPEGFrame,
	scan: JPEGScan,
): ReadonlyArray<readonly [component: number, position: number, column: number, row: number]> {
	return scan.components.flatMap((component, position) => {
		const horizontal = frame.components[component]?.horizontal ?? 1
		const vertical = frame.components[component]?.vertical ?? 1
		return Array.from(
			{ length: horizontal * vertical },
			(_, cell) => [component, position, cell % horizontal, Math.floor(cell / horizontal)] as const,
		)
	})
}

/**
 * Locates the `index`th block a JPEG scan codes, as `stbi__parse_entropy_coded_data` walks them
 * (`stb_image.h` 2.32, lines 3010 to 3136).
 *
 * @remarks
 * A scan of one component codes that component's blocks across its samples, row by row, each its own
 * unit. A scan of more codes whole interleaved units across the frame, each holding `unit`'s blocks.
 * The block's number counts blocks across the component's padded plane, row by row.
 *
 * @param frame - The frame
 * @param scan - The scan
 * @param unit - The scan's interleaved unit, from `collectJPEGUnit`
 * @param index - The block's place in the scan
 * @returns The block's frame component, its scan position, its number, and whether it ends a unit
 *
 * @example
 * ```ts
 * locateJPEGBlock(frame, scan, unit, 0) // [0, 0, 0, false]
 * ```
 */
export function locateJPEGBlock(
	frame: JPEGFrame,
	scan: JPEGScan,
	unit: ReadonlyArray<readonly [component: number, position: number, column: number, row: number]>,
	index: number,
): readonly [component: number, position: number, block: number, last: boolean] {
	if (scan.components.length === 1) {
		const component = scan.components[0] ?? 0
		const across = ((frame.components[component]?.width ?? 0) + 7) >> 3
		const grid = (frame.components[component]?.stride ?? 0) >> 3
		return [component, 0, (index % across) + Math.floor(index / across) * grid, true]
	}
	const [component, position, column, row] = unit[index % unit.length] ?? [0, 0, 0, 0]
	const described = frame.components[component]
	const cell = Math.floor(index / unit.length)
	const x = (cell % frame.columns) * (described?.horizontal ?? 1) + column
	const y = Math.floor(cell / frame.columns) * (described?.vertical ?? 1) + row
	const block = x + y * ((described?.stride ?? 0) >> 3)
	return [component, position, block, index % unit.length === unit.length - 1]
}

/**
 * Decodes one JPEG scan's entropy-coded data into the frame's coefficients, as
 * `stbi__parse_entropy_coded_data` does (`stb_image.h` 2.32, lines 2997 to 3136), restarts
 * included.
 *
 * @remarks
 * `coefficients` holds one plane per frame component, 64 coefficients a block across the padded
 * plane; the scanned components' planes are copied, so the caller's are never changed. After each
 * restart interval the buffer must have met a restart marker, which resets it and the predictions;
 * otherwise the scan stops there, as `stb_image`'s does. A progressive scan of one component skips
 * its remaining blocks after the buffer meets a marker, as `stb_image`'s `nomore` test does.
 *
 * @param bytes - The file's bytes
 * @param offset - The first byte after the scan's header
 * @param frame - The frame
 * @param scan - The scan
 * @param tables - The tables in force
 * @param coefficients - Each component's coefficients before the scan
 * @returns Each component's coefficients after the scan, and the buffer where it stopped
 *
 * @example
 * ```ts
 * const [coefficients, bits] = decodeJPEGScan(bytes, offset, frame, scan, tables, planes)
 * coefficients.length === frame.components.length // true
 * ```
 */
export function decodeJPEGScan(
	bytes: Uint8Array,
	offset: number,
	frame: JPEGFrame,
	scan: JPEGScan,
	tables: JPEGTables,
	coefficients: readonly Int16Array[],
): readonly [coefficients: readonly Int16Array[], bits: JPEGBits] {
	const planes = coefficients.map((plane, component) =>
		scan.components.includes(component) ? plane.slice() : plane,
	)
	const unit = collectJPEGUnit(frame, scan)
	const single = scan.components.length === 1
	const only = frame.components[scan.components[0] ?? 0]
	const blocks = (((only?.width ?? 0) + 7) >> 3) * (((only?.height ?? 0) + 7) >> 3)
	const total = single ? blocks : frame.columns * frame.rows * unit.length
	const interval = tables.interval === 0 ? 0x7fffffff : tables.interval
	const reset: JPEGBits = { offset, buffer: 0, count: 0, marker: undefined, ended: false }
	let bits = reset
	let predictions: readonly number[] = [0, 0, 0, 0]
	let run = 0
	let todo = interval
	for (let index = 0; index < total; index += 1) {
		const [component, position, block, last] = locateJPEGBlock(frame, scan, unit, index)
		const plane = planes[component] ?? new Int16Array(64)
		const previous = plane.subarray(block * 64, block * 64 + 64)
		const dc = tables.dc[scan.dc[position] ?? 0]
		const ac = tables.ac[scan.ac[position] ?? 0]
		const prediction = predictions[component] ?? 0
		if (!frame.progressive) {
			const quantizer = tables.quantizers[frame.components[component]?.quantizer ?? 0]
			const [decoded, after, value] = decodeJPEGBlock(bytes, bits, dc, ac, prediction, quantizer)
			plane.set(decoded, block * 64)
			bits = after
			predictions = predictions.with(component, value)
		} else if (!single || (!bits.ended && scan.start === 0)) {
			const [decoded, after, value] = decodeJPEGDC(bytes, bits, previous, dc, prediction, scan)
			plane.set(decoded, block * 64)
			bits = after
			predictions = predictions.with(component, value)
		} else if (!bits.ended) {
			const [decoded, after, left] =
				scan.high === 0
					? decodeJPEGAC(bytes, bits, previous, ac, run, scan)
					: refineJPEGAC(bytes, bits, previous, ac, run, scan)
			plane.set(decoded, block * 64)
			bits = after
			run = left
		}
		todo -= last ? 1 : 0
		const ready = last && todo <= 0 && bits.count < 24 ? fillJPEGBits(bytes, bits) : bits
		if (last && todo <= 0 && !matchesJPEGRestart(ready.marker)) return [planes, ready]
		if (last && todo <= 0) {
			bits = { ...reset, offset: ready.offset }
			predictions = [0, 0, 0, 0]
			run = 0
			todo = interval
		}
	}
	return [planes, bits]
}

/**
 * Multiplies each of a JPEG plane's coefficients by its quantization step, kept to 16 bits as
 * `stbi__jpeg_dequantize` keeps it (`stb_image.h` 2.32, lines 3138 to 3143).
 *
 * @param coefficients - The plane's coefficients, 64 a block in natural order
 * @param quantizer - The quantization table, or undefined for zeros
 * @returns The dequantized coefficients
 *
 * @example
 * ```ts
 * dequantizeJPEG(Int16Array.of(3, 2), Uint16Array.of(4, 5))[1] // 10
 * ```
 */
export function dequantizeJPEG(
	coefficients: Int16Array,
	quantizer: Uint16Array | undefined,
): Int16Array {
	return Int16Array.from(coefficients, (value, index) => value * (quantizer?.[index % 64] ?? 0))
}

/**
 * Computes one pass of `stb_image`'s integer inverse transform over eight values, `STBI__IDCT_1D`
 * (`stb_image.h` 2.32, lines 2491 to 2526).
 *
 * @remarks
 * Reads the values at `start`, `start + stride`, and so on. The sums stay exact in double
 * precision, so the shift that follows each pass reduces them modulo 2^32 as C's 32-bit `int`
 * arithmetic does.
 *
 * @param values - The values
 * @param start - The first value's index
 * @param stride - The distance between values
 * @returns The even part's `x0` to `x3` and the odd part's `t0` to `t3`
 *
 * @example
 * ```ts
 * computeIDCTPass(Int32Array.of(1, 0, 0, 0, 0, 0, 0, 0), 0, 1) // [4096, 4096, 4096, 4096, 0, 0, 0, 0]
 * ```
 */
export function computeIDCTPass(
	values: Int16Array | Int32Array,
	start: number,
	stride: number,
): readonly [number, number, number, number, number, number, number, number] {
	const [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11] = JPEG_IDCT
	const s0 = values[start] ?? 0
	const s1 = values[start + stride] ?? 0
	const s2 = values[start + 2 * stride] ?? 0
	const s3 = values[start + 3 * stride] ?? 0
	const s4 = values[start + 4 * stride] ?? 0
	const s5 = values[start + 5 * stride] ?? 0
	const s6 = values[start + 6 * stride] ?? 0
	const s7 = values[start + 7 * stride] ?? 0
	const rotated = (s2 + s6) * c0
	const even2 = rotated + s6 * c1
	const even3 = rotated + s2 * c2
	const even0 = (s0 + s4) * 4096
	const even1 = (s0 - s4) * 4096
	const shared = (s7 + s3 + s5 + s1) * c3
	const p1 = shared + (s7 + s1) * c8
	const p2 = shared + (s5 + s3) * c9
	const p3 = (s7 + s3) * c10
	const p4 = (s5 + s1) * c11
	return [
		even0 + even3,
		even1 + even2,
		even1 - even2,
		even0 - even3,
		s7 * c4 + p1 + p3,
		s5 * c5 + p2 + p4,
		s3 * c6 + p2 + p3,
		s1 * c7 + p1 + p4,
	]
}

/**
 * Computes the 8 by 8 samples of one JPEG block from its dequantized coefficients, as
 * `stbi__idct_block` computes them (`stb_image.h` 2.32, lines 2528 to 2585).
 *
 * @remarks
 * The column pass keeps 2 extra bits and takes a column with no AC terms as its DC value times 4; the
 * row pass rounds, adds the level shift of 128, and clamps to 0 through 255. `stb_image` states its
 * SSE2 and NEON routines bit-identical to this one (line 2589).
 *
 * @param block - The 64 coefficients, in natural order
 * @returns The 64 samples, row by row
 *
 * @example
 * ```ts
 * computeIDCT(new Int16Array(64))[0] // 128
 * ```
 */
export function computeIDCT(block: Int16Array): Uint8Array {
	const columns = new Int32Array(64)
	for (let column = 0; column < 8; column += 1) {
		const flat = [8, 16, 24, 32, 40, 48, 56].every((step) => block[column + step] === 0)
		const [x0, x1, x2, x3, t0, t1, t2, t3] = computeIDCTPass(block, column, 8)
		const dc = (block[column] ?? 0) * 4
		columns[column] = flat ? dc : (x0 + 512 + t3) >> 10
		columns[column + 56] = flat ? dc : (x0 + 512 - t3) >> 10
		columns[column + 8] = flat ? dc : (x1 + 512 + t2) >> 10
		columns[column + 48] = flat ? dc : (x1 + 512 - t2) >> 10
		columns[column + 16] = flat ? dc : (x2 + 512 + t1) >> 10
		columns[column + 40] = flat ? dc : (x2 + 512 - t1) >> 10
		columns[column + 24] = flat ? dc : (x3 + 512 + t0) >> 10
		columns[column + 32] = flat ? dc : (x3 + 512 - t0) >> 10
	}
	const samples = new Uint8ClampedArray(64)
	const bias = 65_536 + (128 << 17)
	for (let row = 0; row < 8; row += 1) {
		const [x0, x1, x2, x3, t0, t1, t2, t3] = computeIDCTPass(columns, row * 8, 1)
		samples[row * 8] = (x0 + bias + t3) >> 17
		samples[row * 8 + 7] = (x0 + bias - t3) >> 17
		samples[row * 8 + 1] = (x1 + bias + t2) >> 17
		samples[row * 8 + 6] = (x1 + bias - t2) >> 17
		samples[row * 8 + 2] = (x2 + bias + t1) >> 17
		samples[row * 8 + 5] = (x2 + bias - t1) >> 17
		samples[row * 8 + 3] = (x3 + bias + t0) >> 17
		samples[row * 8 + 4] = (x3 + bias - t0) >> 17
	}
	return new Uint8Array(samples.buffer)
}

/**
 * Computes one JPEG component's padded plane of samples from its dequantized coefficients, one
 * inverse transform a block, as `stb_image` writes its `data` plane.
 *
 * @remarks
 * Only the blocks that hold the component's samples are transformed; the plane's padding past them
 * stays 0, and no output reads it.
 *
 * @param component - The component
 * @param coefficients - Its coefficients, 64 a block across the padded plane
 * @returns The plane, `component.stride` samples a row
 *
 * @example
 * ```ts
 * computeJPEGPlane(component, coefficients).length === component.stride * component.rows // true
 * ```
 */
export function computeJPEGPlane(component: JPEGComponent, coefficients: Int16Array): Uint8Array {
	const plane = new Uint8Array(component.stride * component.rows)
	const across = (component.width + 7) >> 3
	const down = (component.height + 7) >> 3
	for (let index = 0; index < across * down; index += 1) {
		const column = index % across
		const row = Math.floor(index / across)
		const at = (column + row * (component.stride >> 3)) * 64
		const samples = computeIDCT(coefficients.subarray(at, at + 64))
		for (let line = 0; line < 8; line += 1) {
			const start = (row * 8 + line) * component.stride + column * 8
			plane.set(samples.subarray(line * 8, line * 8 + 8), start)
		}
	}
	return plane
}

/**
 * Computes which two rows of a subsampled JPEG plane an output row reads, the nearer first, as
 * `load_jpeg_image`'s `ystep`, `ypos`, `line0`, and `line1` move (`stb_image.h` 2.32, lines 3974 to
 * 4008).
 *
 * @param row - The output row
 * @param vertical - The component's vertical expansion, the largest factor over its own
 * @param height - The rows the component holds
 * @returns The nearer row and the farther row
 *
 * @example
 * ```ts
 * computeChromaRows(1, 2, 52) // [0, 1]
 * computeChromaRows(2, 2, 52) // [1, 0]
 * ```
 */
export function computeChromaRows(
	row: number,
	vertical: number,
	height: number,
): readonly [near: number, far: number] {
	const half = vertical >> 1
	const wraps = Math.floor((half + row) / vertical)
	const later = Math.min(wraps, height - 1)
	const earlier = Math.min(Math.max(wraps - 1, 0), height - 1)
	return (half + row) % vertical >= half ? [later, earlier] : [earlier, later]
}

/**
 * Doubles a JPEG chroma row vertically, `(3 * near + far + 2) >> 2` a sample, as
 * `stbi__resample_row_v_2` does (`stb_image.h` 2.32, lines 3532 to 3540).
 *
 * @param near - The nearer row
 * @param far - The farther row
 * @param width - The samples the row holds
 * @returns The output row
 *
 * @example
 * ```ts
 * resampleChromaVertical(Uint8Array.of(100), Uint8Array.of(0), 1) // Uint8Array [75]
 * ```
 */
export function resampleChromaVertical(
	near: Uint8Array,
	far: Uint8Array,
	width: number,
): Uint8Array {
	return Uint8Array.from(
		{ length: width },
		(_, index) => (3 * (near[index] ?? 0) + (far[index] ?? 0) + 2) >> 2,
	)
}

/**
 * Doubles a JPEG chroma row horizontally, as `stbi__resample_row_h_2` does (`stb_image.h` 2.32,
 * lines 3542 to 3568).
 *
 * @remarks
 * Each output weighs its sample 3 to 1 against the neighbour on its side, and the end samples are
 * copied. The second-to-last output weighs the second-to-last sample over the last, as the source
 * writes it.
 *
 * @param near - The row
 * @param width - The samples the row holds
 * @returns The output row, `2 * width` samples
 *
 * @example
 * ```ts
 * resampleChromaHorizontal(Uint8Array.of(0, 100), 2) // Uint8Array [0, 25, 25, 100]
 * ```
 */
export function resampleChromaHorizontal(near: Uint8Array, width: number): Uint8Array {
	const last = width - 1
	return Uint8Array.from({ length: width * 2 }, (_, index) => {
		const sample = index >> 1
		if (width === 1 || index === 0) return near[0] ?? 0
		if (index === 2 * last + 1) return near[last] ?? 0
		if (index === 1) return ((near[0] ?? 0) * 3 + (near[1] ?? 0) + 2) >> 2
		if (index === 2 * last) return ((near[last - 1] ?? 0) * 3 + (near[last] ?? 0) + 2) >> 2
		const side = index % 2 === 0 ? sample - 1 : sample + 1
		return (3 * (near[sample] ?? 0) + 2 + (near[side] ?? 0)) >> 2
	})
}

/**
 * Doubles a JPEG chroma row on both axes, as `stbi__resample_row_hv_2` does (`stb_image.h` 2.32,
 * lines 3572 to 3594), whose SSE2 and NEON twins compute the same samples.
 *
 * @remarks
 * Each input sample's vertical blend is `t = 3 * near + far`. An output inside the row is
 * `(3 * t + t' + 8) >> 4` of its own sample's `t` and its neighbour's `t'`, and an end output is
 * `(t + 2) >> 2`.
 *
 * @param near - The nearer row
 * @param far - The farther row
 * @param width - The samples the row holds
 * @returns The output row, `2 * width` samples
 *
 * @example
 * ```ts
 * resampleChromaBoth(Uint8Array.of(0, 100), Uint8Array.of(0, 100), 2) // Uint8Array [0, 25, 75, 100]
 * ```
 */
export function resampleChromaBoth(near: Uint8Array, far: Uint8Array, width: number): Uint8Array {
	return Uint8Array.from({ length: width * 2 }, (_, index) => {
		const sample = index === 0 ? 0 : index === 2 * width - 1 ? width - 1 : (index + 1) >> 1
		const current = 3 * (near[sample] ?? 0) + (far[sample] ?? 0)
		if (width === 1 || index === 0 || index === 2 * width - 1) return (current + 2) >> 2
		const previous = 3 * (near[sample - 1] ?? 0) + (far[sample - 1] ?? 0)
		return index % 2 === 1 ? (3 * previous + current + 8) >> 4 : (3 * current + previous + 8) >> 4
	})
}

/**
 * Repeats each sample of a JPEG chroma row `factor` times, as `stbi__resample_row_generic` does
 * (`stb_image.h` 2.32, lines 3713 to 3722).
 *
 * @param near - The row
 * @param width - The samples the row holds
 * @param factor - The horizontal expansion
 * @returns The output row, `width * factor` samples
 *
 * @example
 * ```ts
 * resampleChromaNearest(Uint8Array.of(7, 9), 2, 4) // Uint8Array [7, 7, 7, 7, 9, 9, 9, 9]
 * ```
 */
export function resampleChromaNearest(near: Uint8Array, width: number, factor: number): Uint8Array {
	return Uint8Array.from(
		{ length: width * factor },
		(_, index) => near[Math.floor(index / factor)] ?? 0,
	)
}

/**
 * Expands one row of a JPEG component to the frame's width by the routine `stb_image` picks for its
 * expansion factors (`stb_image.h` 2.32, lines 3981 to 3985).
 *
 * @remarks
 * Factors of 1 and 1 return the nearer row itself; 1 and 2 blend vertically, 2 and 1 horizontally,
 * 2 and 2 on both axes, and every other pair repeats samples across and reads the nearer row alone.
 *
 * @param near - The nearer row
 * @param far - The farther row
 * @param width - The samples the row holds
 * @param horizontal - The horizontal expansion
 * @param vertical - The vertical expansion
 * @returns The expanded row
 *
 * @example
 * ```ts
 * resampleChroma(Uint8Array.of(7), Uint8Array.of(9), 1, 4, 1) // Uint8Array [7, 7, 7, 7]
 * ```
 */
export function resampleChroma(
	near: Uint8Array,
	far: Uint8Array,
	width: number,
	horizontal: number,
	vertical: number,
): Uint8Array {
	if (horizontal === 1 && vertical === 1) return near
	if (horizontal === 1 && vertical === 2) return resampleChromaVertical(near, far, width)
	if (horizontal === 2 && vertical === 1) return resampleChromaHorizontal(near, width)
	if (horizontal === 2 && vertical === 2) return resampleChromaBoth(near, far, width)
	return resampleChromaNearest(near, width, horizontal)
}

/**
 * Converts one row of JPEG YCbCr samples to red, green, and blue, as `stbi__YCbCr_to_RGB_row` does
 * (`stb_image.h` 2.32, lines 3727 to 3750) in 20-bit fixed point, clamped to 0 through 255.
 *
 * @param luma - The Y samples
 * @param blue - The Cb samples
 * @param red - The Cr samples
 * @param width - The pixels the row holds
 * @returns The row's red, green, and blue samples, in turn
 *
 * @example
 * ```ts
 * convertYCbCr(Uint8Array.of(128), Uint8Array.of(128), Uint8Array.of(255), 1) // Uint8Array [255, 37, 128]
 * ```
 */
export function convertYCbCr(
	luma: Uint8Array,
	blue: Uint8Array,
	red: Uint8Array,
	width: number,
): Uint8Array {
	const samples = new Uint8ClampedArray(width * 3)
	for (let index = 0; index < width; index += 1) {
		const y = ((luma[index] ?? 0) << 20) + (1 << 19)
		const cr = (red[index] ?? 0) - 128
		const cb = (blue[index] ?? 0) - 128
		samples[index * 3] = (y + cr * JPEG_YCBCR.red) >> 20
		samples[index * 3 + 1] =
			(y - cr * JPEG_YCBCR.green + ((cb * -JPEG_YCBCR.mixed) & 0xffff0000)) >> 20
		samples[index * 3 + 2] = (y + cb * JPEG_YCBCR.blue) >> 20
	}
	return new Uint8Array(samples.buffer)
}

/**
 * Computes the product of two 8-bit JPEG samples over 255, rounded, as `stbi__blinn_8x8` computes
 * it (`stb_image.h` 2.32, lines 3926 to 3930).
 *
 * @param left - A sample from 0 to 255
 * @param right - A sample from 0 to 255
 * @returns The rounded product over 255, from 0 to 255
 *
 * @example
 * ```ts
 * computeJPEGProduct(255, 128) // 128
 * ```
 */
export function computeJPEGProduct(left: number, right: number): number {
	const product = left * right + 128
	return (product + (product >> 8)) >> 8
}

/**
 * Converts one row of four JPEG components under an Adobe transform of 0 to red, green, and blue:
 * each of the first three samples times the fourth over 255, as `load_jpeg_image` converts CMYK
 * (`stb_image.h` 2.32, lines 4024 to 4032).
 *
 * @param cyan - The first component's samples
 * @param magenta - The second component's samples
 * @param yellow - The third component's samples
 * @param black - The fourth component's samples
 * @param width - The pixels the row holds
 * @returns The row's red, green, and blue samples, in turn
 *
 * @example
 * ```ts
 * convertJPEGCMYK(Uint8Array.of(255), Uint8Array.of(128), Uint8Array.of(0), Uint8Array.of(128), 1) // Uint8Array [128, 64, 0]
 * ```
 */
export function convertJPEGCMYK(
	cyan: Uint8Array,
	magenta: Uint8Array,
	yellow: Uint8Array,
	black: Uint8Array,
	width: number,
): Uint8Array {
	const lines = [cyan, magenta, yellow]
	return Uint8Array.from({ length: width * 3 }, (_, index) =>
		computeJPEGProduct(
			lines[index % 3]?.[Math.floor(index / 3)] ?? 0,
			black[Math.floor(index / 3)] ?? 0,
		),
	)
}

/**
 * Converts one row of four JPEG components under an Adobe transform of 2 to red, green, and blue:
 * the first three converted from YCbCr, then each inverted and times the fourth over 255, as
 * `load_jpeg_image` converts YCCK (`stb_image.h` 2.32, lines 4033 to 4041).
 *
 * @param luma - The Y samples
 * @param blue - The Cb samples
 * @param red - The Cr samples
 * @param black - The fourth component's samples
 * @param width - The pixels the row holds
 * @returns The row's red, green, and blue samples, in turn
 *
 * @example
 * ```ts
 * convertJPEGYCCK(Uint8Array.of(0), Uint8Array.of(128), Uint8Array.of(128), Uint8Array.of(128), 1) // Uint8Array [128, 128, 128]
 * ```
 */
export function convertJPEGYCCK(
	luma: Uint8Array,
	blue: Uint8Array,
	red: Uint8Array,
	black: Uint8Array,
	width: number,
): Uint8Array {
	return convertYCbCr(luma, blue, red, width).map((sample, index) =>
		computeJPEGProduct(255 - sample, black[Math.floor(index / 3)] ?? 0),
	)
}

/**
 * Computes one output row of a decoded JPEG image: each component's row expanded to the frame's
 * width, then converted to red, green, and blue, as `load_jpeg_image` writes a 3-channel row
 * (`stb_image.h` 2.32, lines 3993 to 4050).
 *
 * @remarks
 * One component is gray, copied to all 3 channels. Three components are YCbCr, unless their
 * identifiers spell `RGB`, or an `Adobe` segment's transform is 0 with no `JFIF` segment, when they
 * are copied in order (line 3946). Four components are CMYK under an `Adobe` transform of 0, YCCK
 * under a transform of 2, and otherwise YCbCr with the fourth ignored.
 *
 * @param frame - The frame
 * @param planes - Each component's padded plane, from `computeJPEGPlane`
 * @param tables - The tables in force at the end of the image
 * @param row - The output row
 * @returns The row's red, green, and blue samples, in turn
 *
 * @example
 * ```ts
 * computeJPEGRow(frame, planes, tables, 0).length === frame.width * 3 // true
 * ```
 */
export function computeJPEGRow(
	frame: JPEGFrame,
	planes: readonly Uint8Array[],
	tables: JPEGTables,
	row: number,
): Uint8Array {
	const lines = frame.components.map((component, index) => {
		const plane = planes[index] ?? new Uint8Array(0)
		const horizontal = frame.horizontal / component.horizontal
		const vertical = frame.vertical / component.vertical
		const [near, far] = computeChromaRows(row, vertical, component.height)
		const width = Math.floor((frame.width + horizontal - 1) / horizontal)
		const nearer = plane.subarray(near * component.stride, (near + 1) * component.stride)
		const farther = plane.subarray(far * component.stride, (far + 1) * component.stride)
		return resampleChroma(nearer, farther, width, horizontal, vertical)
	})
	const [luma = new Uint8Array(0), blue = luma, red = luma, black = luma] = lines
	if (lines.length === 4 && tables.transform === 0) {
		return convertJPEGCMYK(luma, blue, red, black, frame.width)
	}
	if (lines.length === 4 && tables.transform === 2) {
		return convertJPEGYCCK(luma, blue, red, black, frame.width)
	}
	const named = frame.components.every((component, index) => component.id === JPEG_TAGS.rgb[index])
	const rgb = lines.length === 3 && (named || (tables.transform === 0 && !tables.jfif))
	if (lines.length >= 3 && !rgb) return convertYCbCr(luma, blue, red, frame.width)
	return Uint8Array.from(
		{ length: frame.width * 3 },
		(_, index) => lines[lines.length === 3 ? index % 3 : 0]?.[Math.floor(index / 3)] ?? 0,
	)
}

/**
 * Reads a JPEG quantization segment into the tables, as `stbi__process_marker` reads `DQT`
 * (`stb_image.h` 2.32, lines 3176 to 3189).
 *
 * @remarks
 * Thrown with the `FORMAT` code on a precision other than 8 or 16 bits, a table number past 3, or a
 * length the tables do not fill.
 *
 * @param bytes - The file's bytes
 * @param offset - The segment's length field
 * @param tables - The tables before the segment
 * @returns The tables after it and the offset after the segment
 *
 * @example
 * ```ts
 * readJPEGQuantizers(bytes, offset, tables)[0].quantizers.length // 4
 * ```
 */
export function readJPEGQuantizers(
	bytes: Uint8Array,
	offset: number,
	tables: JPEGTables,
): readonly [tables: JPEGTables, offset: number] {
	const [declared, start] = readJPEGWord(bytes, offset)
	let left = declared - 2
	let position = start
	let quantizers = tables.quantizers
	for (let step = 0; step < declared; step += 1) {
		if (left <= 0) break
		const [code, after] = readJPEGByte(bytes, position)
		if (code >> 4 > 1 || (code & 15) > 3) {
			throw buildJPEGError(
				`defines quantization table ${code & 15} at precision ${code >> 4}; a table is 0 to 3 at precision 0 or 1`,
				{ offset: position, code },
			)
		}
		const wide = code >> 4 === 1
		const [values, end] = readJPEGBytes(bytes, after, wide ? 128 : 64)
		const table = new Uint16Array(64)
		for (let index = 0; index < 64; index += 1) {
			const value = wide
				? (values[index * 2] ?? 0) * 256 + (values[index * 2 + 1] ?? 0)
				: (values[index] ?? 0)
			table[JPEG_ZIGZAG[index] ?? 63] = value
		}
		quantizers = quantizers.with(code & 15, table)
		left -= wide ? 129 : 65
		position = end
	}
	if (left !== 0) {
		throw buildJPEGError('holds a quantization segment whose length its tables do not fill', {
			offset,
			length: declared,
		})
	}
	return [{ ...tables, quantizers }, position]
}

/**
 * Reads a JPEG Huffman segment into the tables, as `stbi__process_marker` reads `DHT`
 * (`stb_image.h` 2.32, lines 3191 to 3219).
 *
 * @remarks
 * Thrown with the `FORMAT` code on a class past 1, a table number past 3, more than 256 symbols, a
 * length its tables do not fill, or codes that overflow.
 *
 * @param bytes - The file's bytes
 * @param offset - The segment's length field
 * @param tables - The tables before the segment
 * @returns The tables after it and the offset after the segment
 *
 * @example
 * ```ts
 * readHuffmanTables(bytes, offset, tables)[0].dc.length // 4
 * ```
 */
export function readHuffmanTables(
	bytes: Uint8Array,
	offset: number,
	tables: JPEGTables,
): readonly [tables: JPEGTables, offset: number] {
	const [declared, start] = readJPEGWord(bytes, offset)
	let left = declared - 2
	let position = start
	let dc = tables.dc
	let ac = tables.ac
	for (let step = 0; step < declared; step += 1) {
		if (left <= 0) break
		const [code, after] = readJPEGByte(bytes, position)
		const [sizes, listed] = readJPEGBytes(bytes, after, 16)
		const counts = Array.from(sizes)
		const total = counts.reduce((sum, count) => sum + count, 0)
		if (code >> 4 > 1 || (code & 15) > 3 || total > 256) {
			throw buildJPEGError(
				`defines Huffman table ${code & 15} of class ${code >> 4} with ${total} symbols; a table is 0 to 3 of class 0 or 1 with at most 256`,
				{ offset: position, code, total },
			)
		}
		const [values, end] = readJPEGBytes(bytes, listed, total)
		const table = buildJPEGHuffman(counts, values)
		dc = code >> 4 === 0 ? dc.with(code & 15, table) : dc
		ac = code >> 4 === 1 ? ac.with(code & 15, table) : ac
		left -= 17 + total
		position = end
	}
	if (left !== 0) {
		throw buildJPEGError('holds a Huffman segment whose length its tables do not fill', {
			offset,
			length: declared,
		})
	}
	return [{ ...tables, dc, ac }, position]
}

/**
 * Reads a JPEG application or comment segment, as `stbi__process_marker` reads them
 * (`stb_image.h` 2.32, lines 3223 to 3262): a `JFIF` tag sets `jfif`, an `Adobe` tag sets
 * `transform`, and every other byte is passed.
 *
 * @remarks
 * Thrown with the `FORMAT` code on a length under 2.
 *
 * @param bytes - The file's bytes
 * @param offset - The segment's length field
 * @param marker - The segment's marker
 * @param tables - The tables before the segment
 * @returns The tables after it and the offset after the segment
 *
 * @example
 * ```ts
 * readJPEGApplication(bytes, 4, 0xe0, tables)[0].jfif // true
 * ```
 */
export function readJPEGApplication(
	bytes: Uint8Array,
	offset: number,
	marker: number,
	tables: JPEGTables,
): readonly [tables: JPEGTables, offset: number] {
	const [declared, start] = readJPEGWord(bytes, offset)
	if (declared < 2) {
		throw buildJPEGError(`holds a marker 0x${marker.toString(16)} segment of length ${declared}`, {
			offset,
			length: declared,
		})
	}
	const length = declared - 2
	if (marker === 0xe0 && length >= 5) {
		const [tag, after] = readJPEGBytes(bytes, start, 5)
		const jfif = JPEG_TAGS.jfif.every((value, index) => tag[index] === value)
		return [jfif ? { ...tables, jfif } : tables, after + length - 5]
	}
	if (marker === 0xee && length >= 12) {
		const [tag, after] = readJPEGBytes(bytes, start, 6)
		const [fields, end] = readJPEGBytes(bytes, after, 6)
		if (!JPEG_TAGS.adobe.every((value, index) => tag[index] === value)) {
			return [tables, after + length - 6]
		}
		return [{ ...tables, transform: fields[5] ?? 0 }, end + length - 12]
	}
	return [tables, start + length]
}

/**
 * Reads one JPEG marker segment before or between scans into the tables, as `stbi__process_marker`
 * does (`stb_image.h` 2.32, lines 3164 to 3265).
 *
 * @remarks
 * Reads the restart interval, quantization, Huffman, application, and comment segments. Thrown with
 * the `FORMAT` code on a missing marker and on every other marker, arithmetic coding's and lossless
 * coding's among them, which `stb_image` refuses as unknown.
 *
 * @param bytes - The file's bytes
 * @param offset - The segment's length field
 * @param marker - The marker, or undefined when the bytes open none
 * @param tables - The tables before the segment
 * @returns The tables after it and the offset after the segment
 *
 * @example
 * ```ts
 * readJPEGTables(bytes, offset, 0xdd, tables)[0].interval // 5
 * ```
 */
export function readJPEGTables(
	bytes: Uint8Array,
	offset: number,
	marker: number | undefined,
	tables: JPEGTables,
): readonly [tables: JPEGTables, offset: number] {
	if (marker === undefined) {
		throw buildJPEGError('holds bytes where a marker belongs', { offset })
	}
	if (marker === JPEG_MARKERS.interval) {
		const [length, after] = readJPEGWord(bytes, offset)
		const [interval, end] = readJPEGWord(bytes, after)
		if (length !== 4) {
			throw buildJPEGError(`holds a restart interval segment of length ${length}, not 4`, {
				offset,
				length,
			})
		}
		return [{ ...tables, interval }, end]
	}
	if (marker === JPEG_MARKERS.quantization) return readJPEGQuantizers(bytes, offset, tables)
	if (marker === JPEG_MARKERS.huffman) return readHuffmanTables(bytes, offset, tables)
	if ((marker >= 0xe0 && marker <= 0xef) || marker === JPEG_MARKERS.comment) {
		return readJPEGApplication(bytes, offset, marker, tables)
	}
	const code = `0x${marker.toString(16)}`
	if (JPEG_ARITHMETIC.some((value) => value === marker)) {
		throw buildJPEGError(
			`is arithmetic-coded (marker ${code}); the decoder reads Huffman coding only, as stb_image does`,
			{ offset, marker },
		)
	}
	if (JPEG_LOSSLESS.some((value) => value === marker)) {
		throw buildJPEGError(
			`uses lossless or hierarchical coding (marker ${code}); the decoder reads baseline, extended, and progressive coding only, as stb_image does`,
			{ offset, marker },
		)
	}
	throw buildJPEGError(`holds marker ${code}, which the decoder does not read`, { offset, marker })
}

/**
 * Reads a JPEG frame header, as `stbi__process_frame_header` does (`stb_image.h` 2.32, lines 3329
 * to 3421).
 *
 * @remarks
 * A frame holds 1, 3, or 4 components, as `stb_image` reads them (line 3340). Thrown with the
 * `FORMAT` code on a precision other than 8 bits, as `stb_image` refuses 12-bit samples; on a
 * height of 0, which only a later line-count marker sets; and on every other defect `stb_image`
 * refuses, sizes past its 32-bit limits included.
 *
 * @param bytes - The file's bytes
 * @param offset - The segment's length field
 * @param progressive - If `true`, the frame is progressive; if `false`, sequential
 * @returns The frame and the offset after the segment
 *
 * @example
 * ```ts
 * readJPEGFrame(bytes, offset, false)[0].width // 150
 * ```
 */
export function readJPEGFrame(
	bytes: Uint8Array,
	offset: number,
	progressive: boolean,
): readonly [frame: JPEGFrame, offset: number] {
	const [length, measured] = readJPEGWord(bytes, offset)
	const [precision, sized] = readJPEGByte(bytes, measured)
	const [height, tall] = readJPEGWord(bytes, sized)
	const [width, wide] = readJPEGWord(bytes, tall)
	const [count, counted] = readJPEGByte(bytes, wide)
	if (length < 11) {
		throw buildJPEGError(`holds a frame header of length ${length}`, { offset, length })
	}
	if (precision !== 8) {
		throw buildJPEGError(
			`stores ${precision}-bit samples; the decoder reads 8-bit samples only, as stb_image does`,
			{ offset: measured, precision },
		)
	}
	if (height === 0 || width === 0) {
		throw buildJPEGError(
			`declares a size of ${width} by ${height}; the decoder reads a frame whose header declares both sides, as stb_image does`,
			{ offset: sized, width, height },
		)
	}
	if ((count !== 1 && count !== 3 && count !== 4) || length !== 8 + 3 * count) {
		throw buildJPEGError(
			`declares ${count} components in a frame header of length ${length}; a frame holds 1, 3, or 4 in 8 bytes plus 3 a component`,
			{ offset: wide, components: count, length },
		)
	}
	const [fields, end] = readJPEGBytes(bytes, counted, 3 * count)
	const parsed = Array.from({ length: count }, (_, index) => ({
		id: fields[index * 3] ?? 0,
		horizontal: (fields[index * 3 + 1] ?? 0) >> 4,
		vertical: (fields[index * 3 + 1] ?? 0) & 15,
		quantizer: fields[index * 3 + 2] ?? 0,
	}))
	const horizontal = Math.max(1, ...parsed.map((component) => component.horizontal))
	const vertical = Math.max(1, ...parsed.map((component) => component.vertical))
	const defect = parsed.findIndex(
		(component) =>
			component.horizontal < 1 ||
			component.horizontal > 4 ||
			component.vertical < 1 ||
			component.vertical > 4 ||
			component.quantizer > 3,
	)
	const fraction = parsed.findIndex(
		(component) => horizontal % component.horizontal !== 0 || vertical % component.vertical !== 0,
	)
	if (defect >= 0 || fraction >= 0) {
		throw buildJPEGError(
			`declares component ${Math.max(defect, fraction)} with factors or a quantization table stb_image refuses; factors are 1 to 4 and divide the largest, and tables are 0 to 3`,
			{ offset: counted, component: Math.max(defect, fraction) },
		)
	}
	const columns = Math.floor((width + horizontal * 8 - 1) / (horizontal * 8))
	const rows = Math.floor((height + vertical * 8 - 1) / (vertical * 8))
	const components = parsed.map((component) => ({
		...component,
		width: Math.floor((width * component.horizontal + horizontal - 1) / horizontal),
		height: Math.floor((height * component.vertical + vertical - 1) / vertical),
		stride: columns * component.horizontal * 8,
		rows: rows * component.vertical * 8,
	}))
	const limit = 2_147_483_647
	const large =
		width * height > limit ||
		count * width * height > limit ||
		3 * width * height + 1 > limit ||
		components.some(
			(component) => component.stride * component.rows * (progressive ? 2 : 1) + 15 > limit,
		)
	if (large) {
		throw buildJPEGError(
			`declares a size of ${width} by ${height}, past stb_image's 32-bit limits`,
			{ offset: sized, width, height },
		)
	}
	return [{ width, height, progressive, components, horizontal, vertical, columns, rows }, end]
}

/**
 * Reads a JPEG scan header, as `stbi__process_scan_header` does (`stb_image.h` 2.32, lines 3268 to
 * 3305).
 *
 * @remarks
 * Each scanned component reads the tables its last entry in the header names, as `stb_image` keeps
 * them on the component. A sequential scan codes positions 0 to 63 at no successive approximation.
 * Thrown with the `FORMAT` code on a component count past the frame's, a length that does not
 * match it, a component the frame does not hold, a table number past 3, or a band or bit position
 * `stb_image` refuses.
 *
 * @param bytes - The file's bytes
 * @param offset - The segment's length field
 * @param frame - The frame
 * @returns The scan and the offset after the segment
 *
 * @example
 * ```ts
 * readJPEGScan(bytes, offset, frame)[0].components // [0, 1, 2]
 * ```
 */
export function readJPEGScan(
	bytes: Uint8Array,
	offset: number,
	frame: JPEGFrame,
): readonly [scan: JPEGScan, offset: number] {
	const [length, measured] = readJPEGWord(bytes, offset)
	const [count, counted] = readJPEGByte(bytes, measured)
	if (count < 1 || count > 4 || count > frame.components.length || length !== 6 + 2 * count) {
		throw buildJPEGError(
			`declares ${count} components in a scan header of length ${length}; a scan holds 1 to ${frame.components.length} in 6 bytes plus 2 a component`,
			{ offset, components: count, length },
		)
	}
	const [fields, listed] = readJPEGBytes(bytes, counted, 2 * count)
	const ids = Array.from({ length: count }, (_, index) => fields[index * 2] ?? 0)
	const codes = Array.from({ length: count }, (_, index) => fields[index * 2 + 1] ?? 0)
	const components = ids.map((id) => frame.components.findIndex((component) => component.id === id))
	const defect = components.findIndex(
		(component, index) =>
			component < 0 || (codes[index] ?? 0) >> 4 > 3 || ((codes[index] ?? 0) & 15) > 3,
	)
	if (defect >= 0) {
		throw buildJPEGError(
			`scans component ${ids[defect] ?? 0} with tables 0x${(codes[defect] ?? 0).toString(16)}; a scan names a frame component and tables 0 to 3`,
			{ offset: counted, component: ids[defect] ?? 0 },
		)
	}
	const latest = components.map((component) => codes[components.lastIndexOf(component)] ?? 0)
	const [spectral, end] = readJPEGBytes(bytes, listed, 3)
	const start = spectral[0] ?? 0
	const stop = spectral[1] ?? 0
	const high = (spectral[2] ?? 0) >> 4
	const low = (spectral[2] ?? 0) & 15
	const refused = frame.progressive
		? start > 63 || stop > 63 || start > stop || high > 13 || low > 13
		: start !== 0 || high !== 0 || low !== 0
	if (refused) {
		throw buildJPEGError(
			`scans positions ${start} to ${stop} at bits ${high} and ${low}, which a ${frame.progressive ? 'progressive' : 'sequential'} scan does not code`,
			{ offset: listed, start, end: stop, high, low },
		)
	}
	return [
		{
			components,
			dc: latest.map((code) => code >> 4),
			ac: latest.map((code) => code & 15),
			start,
			end: frame.progressive ? stop : 63,
			high,
			low,
		},
		end,
	]
}

/**
 * Reads a JPEG file's opening up to and including its frame header: the start-of-image marker, the
 * segments before the frame, and the frame, as `stbi__decode_jpeg_header` does (`stb_image.h` 2.32,
 * lines 3432 to 3454).
 *
 * @remarks
 * Thrown with the `FORMAT` code when the file opens with no start-of-image marker, ends before its
 * frame, or holds a segment or frame the decoder refuses.
 *
 * @param bytes - The file's bytes
 * @returns The frame, the tables the segments before it define, and the offset after the frame
 *
 * @example
 * ```ts
 * readJPEGHeader(bytes)[0].progressive // false
 * ```
 */
export function readJPEGHeader(
	bytes: Uint8Array,
): readonly [frame: JPEGFrame, tables: JPEGTables, offset: number] {
	const [first, opened] = readJPEGMarker(bytes, 0, undefined)
	if (first !== JPEG_MARKERS.start) {
		throw buildJPEGError('opens with no start-of-image marker', { offset: 0 })
	}
	const frames: readonly number[] = [
		JPEG_MARKERS.baseline,
		JPEG_MARKERS.extended,
		JPEG_MARKERS.progressive,
	]
	const [opening, after] = readJPEGMarker(bytes, opened, undefined)
	const empty: JPEGTables = {
		quantizers: [undefined, undefined, undefined, undefined],
		dc: [undefined, undefined, undefined, undefined],
		ac: [undefined, undefined, undefined, undefined],
		interval: 0,
		jfif: false,
		transform: undefined,
	}
	let marker = opening
	let offset = after
	let tables = empty
	for (let step = 0; step < bytes.length; step += 1) {
		if (marker !== undefined && frames.includes(marker)) break
		const [read, consumed] = readJPEGTables(bytes, offset, marker, tables)
		const [next, later] = seekJPEGMarker(bytes, consumed)
		tables = read
		marker = next
		offset = later
	}
	if (marker === undefined || !frames.includes(marker)) {
		throw buildJPEGError('ends before its start-of-frame marker', { offset })
	}
	const [frame, end] = readJPEGFrame(bytes, offset, marker === JPEG_MARKERS.progressive)
	return [frame, tables, end]
}

/**
 * Decodes every scan of a JPEG file after its frame header into the frame's coefficients, reading
 * the segments between scans, up to the end-of-image marker, as `stbi__decode_jpeg_image` does
 * (`stb_image.h` 2.32, lines 3479 to 3514).
 *
 * @remarks
 * After each scan, bytes up to the next marker are passed and one restart marker is skipped.
 * Thrown with the `FORMAT` code when the file ends before its end-of-image marker, on a line-count
 * segment that does not repeat the frame's height, or on a scan or segment the decoder refuses.
 *
 * @param bytes - The file's bytes
 * @param frame - The frame
 * @param tables - The tables the segments before the frame define
 * @param offset - The offset after the frame header
 * @returns Each component's coefficients, and the tables in force at the end of the image
 *
 * @example
 * ```ts
 * const [frame, tables, offset] = readJPEGHeader(bytes)
 * decodeJPEGScans(bytes, frame, tables, offset)[0].length === frame.components.length // true
 * ```
 */
export function decodeJPEGScans(
	bytes: Uint8Array,
	frame: JPEGFrame,
	tables: JPEGTables,
	offset: number,
): readonly [coefficients: readonly Int16Array[], tables: JPEGTables] {
	const [opening, after] = readJPEGMarker(bytes, offset, undefined)
	const empty = frame.components.map(
		(component) => new Int16Array(component.stride * component.rows),
	)
	let marker = opening
	let position = after
	let current = tables
	let coefficients: readonly Int16Array[] = empty
	for (let step = 0; step < bytes.length; step += 1) {
		if (marker === JPEG_MARKERS.end) break
		if (marker === JPEG_MARKERS.scan) {
			const [scan, scanned] = readJPEGScan(bytes, position, frame)
			const [decoded, bits] = decodeJPEGScan(bytes, scanned, frame, scan, current, coefficients)
			const [pending, resumed] =
				bits.marker === undefined ? findJPEGMarker(bytes, bits.offset) : [bits.marker, bits.offset]
			const [next, later] = readJPEGMarker(bytes, resumed, pending)
			const [following, end] = matchesJPEGRestart(next)
				? readJPEGMarker(bytes, later, undefined)
				: [next, later]
			coefficients = decoded
			marker = following
			position = end
		} else if (marker === JPEG_MARKERS.lines) {
			const [length, counted] = readJPEGWord(bytes, position)
			const [lines, end] = readJPEGWord(bytes, counted)
			if (length !== 4 || lines !== frame.height) {
				throw buildJPEGError(
					`holds a line-count segment of length ${length} for ${lines} lines; the frame has ${frame.height} lines`,
					{ offset: position, length, lines },
				)
			}
			const [next, later] = readJPEGMarker(bytes, end, undefined)
			marker = next
			position = later
		} else {
			const [read, consumed] = readJPEGTables(bytes, position, marker, current)
			const [next, later] = readJPEGMarker(bytes, consumed, undefined)
			current = read
			marker = next
			position = later
		}
	}
	if (marker !== JPEG_MARKERS.end) {
		throw buildJPEGError('ends before its end-of-image marker', { offset: position })
	}
	return [coefficients, current]
}

/**
 * Decodes a JPEG file to its pixels as `stb_image` 2.32 decodes it for 3 channels, the path
 * llama.cpp's `mtmd` reads an image through.
 *
 * @remarks
 * Reads baseline, extended sequential, and progressive Huffman coding; one component, gray, or
 * three, YCbCr, or red, green, and blue where the component identifiers spell `RGB` or an `Adobe`
 * segment says so without a `JFIF` one; four, CMYK or YCCK by the `Adobe` segment's transform, or
 * YCbCr with the fourth ignored where no `Adobe` segment names either; sampling factors from 1 to 4
 * that divide the largest; and restart markers. Every step is `stb_image`'s integer arithmetic: the
 * inverse transform, the chroma upsampling, and the colour conversion. No EXIF orientation is
 * applied, as `stb_image` reads none. Thrown with the `FORMAT` code on 12-bit samples and arithmetic
 * coding, which `stb_image` refuses, and on every file `stb_image` refuses as corrupt.
 *
 * @param bytes - The file's bytes
 * @returns The decoded image
 *
 * @example
 * ```ts
 * const raster = decodeJPEG(bytes)
 * raster.samples.length === raster.width * raster.height * 3 // true
 * ```
 */
export function decodeJPEG(bytes: Uint8Array): Raster {
	const [frame, tables, offset] = readJPEGHeader(bytes)
	const [coefficients, final] = decodeJPEGScans(bytes, frame, tables, offset)
	const planes = frame.components.map((component, index) => {
		const stored = coefficients[index] ?? new Int16Array(0)
		const quantizer = final.quantizers[component.quantizer]
		return computeJPEGPlane(
			component,
			frame.progressive ? dequantizeJPEG(stored, quantizer) : stored,
		)
	})
	const samples = new Uint8Array(frame.width * frame.height * 3)
	for (let row = 0; row < frame.height; row += 1) {
		samples.set(computeJPEGRow(frame, planes, final, row), row * frame.width * 3)
	}
	return { width: frame.width, height: frame.height, samples }
}

/**
 * Reads a number's single-precision bits as a 32-bit unsigned integer.
 *
 * @remarks
 * A pass program's uniform block holds 32-bit unsigned integers alone, so a float, such as an
 * epsilon, travels as these bits, and the program reads it back through `bitcast<f32>`.
 *
 * @example
 * ```ts
 * readFloatBits(1) // 1065353216
 * ```
 */
export function readFloatBits(value: number): number {
	return new Uint32Array(Float32Array.of(value).buffer)[0] ?? 0
}

/**
 * Computes a dispatch's workgroup counts for a number of workgroups: the x axis up to the device's
 * per-axis limit, then the y axis.
 *
 * @remarks
 * A pass program reads its workgroup's index as `x + y * xs`, so a workgroup past the total finds
 * no work and writes nothing. Thrown with the `DEVICE` code when the total passes the square of the
 * device's `groups` limit.
 *
 * @param total - The number of workgroups
 * @param limits - The device's limits
 * @returns The counts on the x, y, and z axes
 *
 * @example
 * ```ts
 * computePassGroups(70_000, { ...limits, groups: 65_535 }) // [65535, 2, 1]
 * ```
 */
export function computePassGroups(
	total: number,
	limits: DeviceLimits,
): readonly [x: number, y: number, z: number] {
	const x = Math.max(1, Math.min(total, limits.groups))
	const y = Math.max(1, Math.ceil(total / x))
	if (y > limits.groups) {
		throw new InferError(
			`A pass of ${total} workgroups passes the device's ${limits.groups} on each of two axes.`,
			{ code: 'DEVICE', context: { total, groups: limits.groups } },
		)
	}
	return [x, y, 1]
}

/**
 * Builds the storage binding that holds a byte range of one device buffer, its offset rounded down to
 * the device's alignment, and the range's byte offset within it.
 *
 * @remarks
 * The binding's size rounds up to a whole 32-bit word. Thrown with the `DEVICE` code when the
 * binding passes the device's `binding` limit.
 *
 * @param buffer - The index of the device buffer
 * @param start - The range's first byte
 * @param end - The byte after the range
 * @param limits - The device's limits
 * @returns The binding, and the byte offset of `start` from the binding's first byte
 *
 * @example
 * ```ts
 * buildPassBinding(1, 1_000, 1_064, { ...limits, alignment: 256 }) // [{ buffer: 1, offset: 768, size: 296 }, 232]
 * ```
 */
export function buildPassBinding(
	buffer: number,
	start: number,
	end: number,
	limits: DeviceLimits,
): readonly [binding: PassBinding, offset: number] {
	const offset = start - (start % limits.alignment)
	const size = alignOffset(end - offset, 4)
	if (size > limits.binding) {
		throw new InferError(
			`A binding of ${size} bytes passes the device's limit of ${limits.binding}.`,
			{ code: 'DEVICE', context: { buffer, start, end, binding: limits.binding } },
		)
	}
	return [{ buffer, offset, size }, start - offset]
}

/**
 * Builds the parts a matrix run splits into across storage bindings: runs of whole rows, each
 * binding at most the device's `binding` limit, in row order.
 *
 * @remarks
 * `run.offset` counts bytes in the weights' device buffer, buffer 1 of a `PassPlan`. A `Q8_0` run
 * sits there as `repackQ8_0Run` repacks it, so each part binds its codes and its scales apart; every
 * other format binds its rows' bytes once. Each part gives its first row, its row count, its
 * bindings, and the byte offset of the part's first row in each binding. A part holds at most
 * `PASS_TILE` rows for each workgroup the device's `groups` limit admits. Thrown with the `DEVICE`
 * code when a binding cannot hold one row.
 *
 * @param limits - The device's limits
 * @param run - The run, its offset counted in the weights' buffer
 * @param columns - The width of each row
 * @param first - The row to split from. Default: 0
 * @returns The parts
 *
 * @example
 * ```ts
 * buildMatrixParts({ ...limits, binding: 8_192 }, { offset: 0, format: 'F32', rows: 64 }, 64).length // 2
 * ```
 */
export function buildMatrixParts(
	limits: DeviceLimits,
	run: MatrixLayout,
	columns: number,
	first = 0,
	buffer = 1,
): ReadonlyArray<
	readonly [
		first: number,
		rows: number,
		bindings: readonly PassBinding[],
		offsets: readonly number[],
	]
> {
	if (first >= run.rows) return []
	const { elements, bytes } = GGUF_BLOCKS[run.format]
	const packed = run.format === 'Q8_0'
	const pitches = packed ? [columns, columns / 16] : [(columns / elements) * bytes]
	const starts = packed ? [run.offset, run.offset + run.rows * columns] : [run.offset]
	const room = limits.binding - (limits.binding % 4)
	const fits = pitches.map((pitch, index) =>
		Math.floor((room - (((starts[index] ?? 0) + first * pitch) % limits.alignment)) / pitch),
	)
	const rows = Math.min(run.rows - first, PASS_GEMM_TILE * limits.groups, ...fits)
	if (rows < 1) {
		throw new InferError(
			`A binding of ${limits.binding} bytes holds no row of a ${run.format} matrix ${columns} wide.`,
			{ code: 'DEVICE', context: { binding: limits.binding, format: run.format, columns } },
		)
	}
	const windows = pitches.map((pitch, index) => {
		const start = (starts[index] ?? 0) + first * pitch
		return buildPassBinding(buffer, start, start + rows * pitch, limits)
	})
	return [
		[first, rows, windows.map(([binding]) => binding), windows.map(([, offset]) => offset)],
		...buildMatrixParts(limits, run, columns, first + rows, buffer),
	]
}

/**
 * Builds the `embed` passes that write each token's embedding row into the residual rows, one per
 * part of the embedding matrix.
 *
 * @remarks
 * The forward writes each row's token id, as a 32-bit unsigned integer, at element `ids` of the
 * state before the passes run; each part's pass writes the rows whose ids fall in its rows. Offsets
 * in `options` count the state's 32-bit elements, and `embedding.offset` counts bytes in the
 * weights' buffer. The decoded rows equal `widenTensor`'s.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param embedding - The embedding matrix
 * @param options - The row width as `columns`, the token ids' offset as `ids`, the first residual
 * row's offset as `destination`, and the token count as `count`
 * @returns The passes, in part order
 *
 * @example
 * ```ts
 * buildEmbedPasses(limits, state, embedding, { columns: 1024, ids, destination, count: 4 })[0]?.program // 'embed'
 * ```
 */
export function buildEmbedPasses(
	limits: DeviceLimits,
	state: PassBinding,
	embedding: MatrixLayout,
	options: {
		readonly columns: number
		readonly ids: number
		readonly destination: number
		readonly count: number
		readonly buffer?: number
	},
): readonly PassDispatch[] {
	const { columns, ids, destination, count, buffer = 1 } = options
	return buildMatrixParts(limits, embedding, columns, 0, buffer).map(
		([first, rows, bindings, offsets]): PassDispatch => ({
			program: 'embed',
			format: embedding.format,
			bindings: [state, ...bindings],
			groups: computePassGroups(Math.ceil((count * columns) / PASS_WORKGROUP), limits),
			parameters: [offsets[0] ?? 0, offsets[1] ?? 0, rows, first, columns, ids, destination, count],
		}),
	)
}

/**
 * Builds the `multiply` passes of one matrix run over `count` activation rows, one per part of the
 * run.
 *
 * @remarks
 * Each pass writes `output[t * stride + r]`, `r` the part's rows from its first, of the product of
 * weight row `r` and activation row `t`, the activation rows `columns` wide from `source`. The run's
 * rows are decoded as `widenTensor` decodes them and the activations are read unrounded. A pass of
 * fewer than `PASS_DECODE` rows takes the program's `decode` entry and dispatches a workgroup per
 * `PASS_DECODE` weight rows; one of more takes its `tile` entry and dispatches a workgroup per
 * `PASS_TILE` weight rows and `PASS_TILE` activation rows. Thrown with the `DEVICE` code when the
 * activation rows' tiles pass the device's `groups` limit.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param run - The run, its offset counted in the weights' buffer
 * @param options - The activation rows' width as `columns`, their count as `count`, their offset as
 * `source`, and the output rows' offset and stride as `destination`
 * @returns The passes, in part order
 *
 * @example
 * ```ts
 * buildMultiplyPasses(limits, state, run, { columns: 1024, count: 1, source, destination: { offset, stride: 2048 } })
 * ```
 */
export function buildMultiplyPasses(
	limits: DeviceLimits,
	state: PassBinding,
	run: MatrixLayout,
	options: {
		readonly columns: number
		readonly count: number
		readonly source: number
		readonly destination: { readonly offset: number; readonly stride: number }
		readonly buffer?: number
	},
): readonly PassDispatch[] {
	const { columns, count, source, destination, buffer = 1 } = options
	const largeTile = count >= PASS_GEMM_TILE
	const tiled = count >= PASS_GEMM_MIN
	const tileWidth = largeTile ? PASS_TILE : PASS_GEMM_TILE
	if (tiled && Math.ceil(count / tileWidth) > limits.groups) {
		throw new InferError(
			`A multiply of ${count} activation rows passes the device's ${limits.groups} workgroups on an axis.`,
			{ code: 'DEVICE', context: { count, groups: limits.groups } },
		)
	}
	return buildMatrixParts(limits, run, columns, 0, buffer).map(
		([first, rows, bindings, offsets]): PassDispatch => ({
			program: 'multiply',
			format: run.format,
			bindings: [state, ...bindings],
			groups: tiled
				? [Math.ceil(rows / tileWidth), Math.ceil(count / tileWidth), 1]
				: computePassGroups(Math.ceil(rows / PASS_DECODE), limits),
			parameters: [
				offsets[0] ?? 0,
				offsets[1] ?? 0,
				rows,
				columns,
				source,
				destination.offset + first,
				destination.stride,
				count,
			],
		}),
	)
}

/**
 * Builds the `normalize` pass that writes rows RMS-normalized and multiplied by one gain, as
 * `writeNormedRows` writes them.
 *
 * @remarks
 * The pass reads `count * heads` rows of `width` elements, row `h` of token `t` at `source.offset +
 * t * source.stride + h * source.pitch`, and writes each at the same place under `destination`,
 * which can be the source. Each row's scale is `inverseSqrt(mean(x²) + epsilon)`, its squares summed
 * by one workgroup. `gain` counts bytes in the weights' buffer, and every other offset counts the
 * state's elements.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param gain - The byte offset of the `width` gains
 * @param options - The row width, the epsilon, the token count, the rows each token holds as
 * `heads`, and where the rows are read and written
 * @returns The pass
 *
 * @example
 * ```ts
 * buildNormalizePass(limits, state, gain, { width: 1024, epsilon, count: 1, heads: 1, source, destination }).program // 'normalize'
 * ```
 */
export function buildNormalizePass(
	limits: DeviceLimits,
	state: PassBinding,
	gain: number,
	options: {
		readonly width: number
		readonly epsilon: number
		readonly count: number
		readonly heads: number
		readonly source: { readonly offset: number; readonly stride: number; readonly pitch: number }
		readonly destination: {
			readonly offset: number
			readonly stride: number
			readonly pitch: number
		}
		readonly buffer?: number
	},
): PassDispatch {
	const { width, epsilon, count, heads, source, destination, buffer = 1 } = options
	const [binding, offset] = buildPassBinding(buffer, gain, gain + 4 * width, limits)
	return {
		program: 'normalize',
		bindings: [state, binding],
		groups: computePassGroups(count * heads, limits),
		parameters: [
			source.offset,
			source.stride,
			source.pitch,
			destination.offset,
			destination.stride,
			destination.pitch,
			count,
			heads,
			width,
			offset / 4,
			readFloatBits(epsilon),
		],
	}
}

/**
 * Builds the `unit` pass that scales rows to unit length in place, as `writeUnitRows` scales them.
 *
 * @remarks
 * Token `t` holds `rows` rows of `width` elements end to end from `base + t * stride`, each scaled by
 * `inverseSqrt(Σx² + epsilon)`. Offsets count the state's elements.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param options - The first row's offset as `base`, the token stride, the rows per token, the row
 * width, the epsilon, and the token count
 * @returns The pass
 *
 * @example
 * ```ts
 * buildUnitPass(limits, state, { base, stride: 8224, rows: 32, width: 128, epsilon, count: 1 }).program // 'unit'
 * ```
 */
export function buildUnitPass(
	limits: DeviceLimits,
	state: PassBinding,
	options: {
		readonly base: number
		readonly stride: number
		readonly rows: number
		readonly width: number
		readonly epsilon: number
		readonly count: number
	},
): PassDispatch {
	const { base, stride, rows, width, epsilon, count } = options
	return {
		program: 'unit',
		bindings: [state],
		groups: computePassGroups(count * rows, limits),
		parameters: [base, stride, rows, width, count, readFloatBits(epsilon)],
	}
}

/**
 * Builds the `sigmoid` pass that writes the logistic sigmoid of each of a gathered row's elements.
 *
 * @remarks
 * Element `e` of token `t` reads `source.offset + t * source.stride + floor(e / source.span) *
 * source.pitch + e % source.span`, so a row gathers spans `pitch` apart, and writes `destination.offset
 * + t * destination.stride + e`, which can be the element it read. Offsets count the state's
 * elements.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param options - The token count, the row width, and where the rows are read and written
 * @returns The pass
 *
 * @example
 * ```ts
 * buildSigmoidPass(limits, state, { count: 1, width: 16, source: { offset, stride, span: 16, pitch: 0 }, destination: { offset, stride } }).program // 'sigmoid'
 * ```
 */
export function buildSigmoidPass(
	limits: DeviceLimits,
	state: PassBinding,
	options: {
		readonly count: number
		readonly width: number
		readonly source: {
			readonly offset: number
			readonly stride: number
			readonly span: number
			readonly pitch: number
		}
		readonly destination: { readonly offset: number; readonly stride: number }
	},
): PassDispatch {
	const { count, width, source, destination } = options
	return {
		program: 'sigmoid',
		bindings: [state],
		groups: computePassGroups(Math.ceil((count * width) / PASS_WORKGROUP), limits),
		parameters: [
			source.offset,
			source.stride,
			source.span,
			source.pitch,
			destination.offset,
			destination.stride,
			count,
			width,
		],
	}
}

/**
 * Builds the `rotate` pass that turns the first `2 * pairs` elements of each head in place by its
 * token's rotary position, as an attention mixer turns them.
 *
 * @remarks
 * Head `h` of token `t` starts at `base + t * stride + h * pitch`, and token `t` turns by position
 * `past + t`. Each pair pairs adjacent elements where `interleaved` is `true` and elements `pairs`
 * apart otherwise, and reads its cosine and sine from the table `computeRotaryImage` writes, at byte
 * `table` of the weights' buffer. Every other offset counts the state's elements.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param table - The byte offset of the rotary table
 * @param options - The first head's offset as `base`, the token stride, the head count, the head
 * pitch, the pairs per head, whether pairs are adjacent, the past, and the token count
 * @returns The pass
 *
 * @example
 * ```ts
 * buildRotatePass(limits, state, table, { base, stride, heads: 8, pitch: 256, pairs: 32, interleaved: false, past: 12, count: 1 }).program // 'rotate'
 * ```
 */
export function buildRotatePass(
	limits: DeviceLimits,
	state: PassBinding,
	table: number,
	options: {
		readonly base: number
		readonly stride: number
		readonly heads: number
		readonly pitch: number
		readonly pairs: number
		readonly interleaved: boolean
		readonly past: number
		readonly count: number
		readonly mode?: 'forward' | 'inverse' | 'shift'
		readonly buffer?: number
	},
): PassDispatch {
	const {
		base,
		stride,
		heads,
		pitch,
		pairs,
		interleaved,
		past,
		count,
		mode = 'forward',
		buffer = 1,
	} = options
	const tableEnd =
		mode === 'shift' ? table + 8 * pairs * (past + 1) : table + 8 * pairs * (past + count)
	const [binding, offset] = buildPassBinding(buffer, table, tableEnd, limits)
	const modeCode = mode === 'inverse' ? 1 : mode === 'shift' ? 2 : 0
	return {
		program: 'rotate',
		bindings: [state, binding],
		groups: computePassGroups(Math.ceil((count * heads * pairs) / PASS_WORKGROUP), limits),
		parameters: [
			base,
			stride,
			heads,
			pitch,
			pairs,
			interleaved ? 1 : 0,
			past,
			count,
			offset / 4,
			...(modeCode === 0 ? [] : [modeCode]),
		],
	}
}

/**
 * Builds the `copy` pass that copies `count` rows of `width` elements bit for bit.
 *
 * @remarks
 * Row `t` reads from `source.offset + t * source.stride` and writes to `destination.offset + t *
 * destination.stride`; the two ranges must not overlap. Offsets count the state's elements.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param options - The row count, the row width, and where the rows are read and written
 * @returns The pass
 *
 * @example
 * ```ts
 * buildCopyPass(limits, state, { count: 1, width: 512, source: { offset, stride }, destination: { offset: keys, stride: 512 } }).program // 'copy'
 * ```
 */
export function buildCopyPass(
	limits: DeviceLimits,
	state: PassBinding,
	options: {
		readonly count: number
		readonly width: number
		readonly source: { readonly offset: number; readonly stride: number }
		readonly destination: { readonly offset: number; readonly stride: number }
	},
): PassDispatch {
	const { count, width, source, destination } = options
	return {
		program: 'copy',
		bindings: [state],
		groups: computePassGroups(Math.ceil((count * width) / PASS_WORKGROUP), limits),
		parameters: [
			source.offset,
			source.stride,
			destination.offset,
			destination.stride,
			count,
			width,
		],
	}
}

/**
 * Builds the `attend` pass of causal attention over cached keys and values, as `attendRows` runs it,
 * one workgroup per token and query head.
 *
 * @remarks
 * Query head `h` of token `t` sits at `query.offset + t * query.stride + h * query.pitch` and attends
 * key-value group `floor(h / ratio)` at cache rows 0 to `past + t`, the rows `span` apart from
 * `keys` and `values`. Its scores take the scale `1 / √width` rounded to single precision, its
 * weights `exp(score - peak)`, and its output, at `destination.offset + t * destination.stride + h *
 * width`, the weighted mean of the values. Offsets count the state's elements. Thrown with the
 * `ARGUMENT` code when `width` passes 512, the most lanes the program's workgroup holds.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param options - Where the queries, keys, values, and outputs sit, the cache row width as `span`,
 * the past, the token count, the query heads, the query heads per group as `ratio`, and the head
 * width
 * @returns The pass
 *
 * @example
 * ```ts
 * buildAttendPass(limits, state, { query, keys, values, span: 512, destination, past: 12, count: 1, heads: 8, ratio: 4, width: 256 }).program // 'attend'
 * ```
 */
export function buildAttendPass(
	limits: DeviceLimits,
	state: PassBinding,
	options: {
		readonly query: { readonly offset: number; readonly stride: number; readonly pitch: number }
		readonly keys: number
		readonly values: number
		readonly span: number
		readonly destination: { readonly offset: number; readonly stride: number }
		readonly past: number
		readonly count: number
		readonly heads: number
		readonly ratio: number
		readonly width: number
	},
): PassDispatch {
	const { query, keys, values, span, destination, past, count, heads, ratio, width } = options
	if (width > 8 * PASS_WORKGROUP) {
		throw new InferError(
			`An attention pass holds heads of at most ${8 * PASS_WORKGROUP} lanes; it was asked for ${width}.`,
			{ code: 'ARGUMENT', context: { width } },
		)
	}
	return {
		program: 'attend',
		bindings: [state],
		groups: computePassGroups(count * heads, limits),
		parameters: [
			query.offset,
			query.stride,
			query.pitch,
			keys,
			values,
			span,
			destination.offset,
			destination.stride,
			past,
			count,
			heads,
			ratio,
			width,
			readFloatBits(1 / Math.sqrt(width)),
		],
	}
}

/**
 * Builds the `scale` pass that multiplies each of `length` elements by the factor at the same index
 * from `factors`, in place.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param options - The first element's offset as `base`, the first factor's offset as `factors`, and
 * the element count, each counting the state's elements
 * @returns The pass
 *
 * @example
 * ```ts
 * buildScalePass(limits, state, { base: attended, factors: gates, length: 2048 }).program // 'scale'
 * ```
 */
export function buildScalePass(
	limits: DeviceLimits,
	state: PassBinding,
	options: { readonly base: number; readonly factors: number; readonly length: number },
): PassDispatch {
	const { base, factors, length } = options
	return {
		program: 'scale',
		bindings: [state],
		groups: computePassGroups(Math.ceil(length / PASS_WORKGROUP), limits),
		parameters: [base, factors, length],
	}
}

/**
 * Builds the `add` pass that adds each of `length` elements from `source` into the element at the
 * same index from `base`, as a forward's residual sum adds them.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param options - The first sum's offset as `base`, the first addend's offset as `source`, and the
 * element count, each counting the state's elements
 * @returns The pass
 *
 * @example
 * ```ts
 * buildAddPass(limits, state, { base: residual, source: normed, length: 1024 }).program // 'add'
 * ```
 */
export function buildAddPass(
	limits: DeviceLimits,
	state: PassBinding,
	options: { readonly base: number; readonly source: number; readonly length: number },
): PassDispatch {
	const { base, source, length } = options
	return {
		program: 'add',
		bindings: [state],
		groups: computePassGroups(Math.ceil(length / PASS_WORKGROUP), limits),
		parameters: [base, source, length],
	}
}

/**
 * Builds the `gate` pass of the SwiGLU gate, as `gateRows` runs it.
 *
 * @remarks
 * Token `t`'s row from `source` holds `width` gate values, then `width` up values; the pass writes
 * `gate / (1 + exp(-gate)) * up` at `destination + t * width`. Offsets count the state's elements.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param options - The gate and up rows' offset, the product rows' offset, the width, and the token
 * count
 * @returns The pass
 *
 * @example
 * ```ts
 * buildGatePass(limits, state, { source: gated, destination: product, width: 3584, count: 1 }).program // 'gate'
 * ```
 */
export function buildGatePass(
	limits: DeviceLimits,
	state: PassBinding,
	options: {
		readonly source: number
		readonly destination: number
		readonly width: number
		readonly count: number
	},
): PassDispatch {
	const { source, destination, width, count } = options
	return {
		program: 'gate',
		bindings: [state],
		groups: computePassGroups(Math.ceil((count * width) / PASS_WORKGROUP), limits),
		parameters: [source, destination, width, count],
	}
}

/**
 * Builds the `convolve` pass of a delta block's causal convolution, as `convolveRows` runs it, one
 * invocation per channel.
 *
 * @remarks
 * Each channel reads its three earlier inputs from the window, `channels` elements a row, or zeros
 * where `cold` is `true`, convolves each of `count` rows from `rows` in order with its four taps,
 * stores the sum's SiLU over its input, and writes its last three inputs back to the window. `taps`
 * counts bytes in the weights' buffer, and every other offset counts the state's elements.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param taps - The byte offset of the taps, four for each channel
 * @param options - The rows' offset and stride, the window's offset, the row count, the channel
 * count, and whether the window starts from zeros
 * @returns The pass
 *
 * @example
 * ```ts
 * buildConvolvePass(limits, state, taps, { rows, stride: 8224, window, count: 1, channels: 6144, cold: false }).program // 'convolve'
 * ```
 */
export function buildConvolvePass(
	limits: DeviceLimits,
	state: PassBinding,
	taps: number,
	options: {
		readonly rows: number
		readonly stride: number
		readonly window: number
		readonly count: number
		readonly channels: number
		readonly cold: boolean
		readonly buffer?: number
	},
): PassDispatch {
	const { rows, stride, window, count, channels, cold, buffer = 1 } = options
	const [binding, offset] = buildPassBinding(buffer, taps, taps + 16 * channels, limits)
	return {
		program: 'convolve',
		bindings: [state, binding],
		groups: computePassGroups(Math.ceil(channels / PASS_WORKGROUP), limits),
		parameters: [rows, stride, window, count, channels, offset / 4, cold ? 1 : 0],
	}
}

/**
 * Builds the `decay` pass that replaces each value head's alpha by its decay factor in place, as
 * `computeDecay` computes it.
 *
 * @remarks
 * Token `t`'s `width` alphas sit from `base + t * stride`; each becomes `exp(softplus(alpha + bias) *
 * factor)`, the softplus `log(1 + e^x)` or `x` itself above 20. `weights.bias` and `weights.factor`
 * count bytes in the weights' buffer, and every other offset counts the state's elements.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param weights - The byte offsets of the value heads' biases and factors
 * @param options - The first alpha's offset as `base`, the token stride, the value heads as `width`,
 * and the token count
 * @returns The pass
 *
 * @example
 * ```ts
 * buildDecayPass(limits, state, { bias, factor }, { base, stride: 8224, width: 16, count: 1 }).program // 'decay'
 * ```
 */
export function buildDecayPass(
	limits: DeviceLimits,
	state: PassBinding,
	weights: {
		readonly bias: number
		readonly factor: number
		readonly biasBuffer?: number
		readonly factorBuffer?: number
	},
	options: {
		readonly base: number
		readonly stride: number
		readonly width: number
		readonly count: number
	},
): PassDispatch {
	const { base, stride, width, count } = options
	const [biases, bias] = buildPassBinding(
		weights.biasBuffer ?? 1,
		weights.bias,
		weights.bias + 4 * width,
		limits,
	)
	const [factors, factor] = buildPassBinding(
		weights.factorBuffer ?? 1,
		weights.factor,
		weights.factor + 4 * width,
		limits,
	)
	return {
		program: 'decay',
		bindings: [state, biases, factors],
		groups: computePassGroups(Math.ceil((count * width) / PASS_WORKGROUP), limits),
		parameters: [base, stride, width, count, bias / 4, factor / 4],
	}
}

/**
 * Builds the `recur` pass of the gated delta rule, as `recurRows` runs it, one invocation per matrix
 * row of each value head.
 *
 * @remarks
 * A projection row of `stride` elements from `rows` holds the unit query heads, the unit key heads,
 * the value heads, the gate, then each value head's beta and decay. Value head `j` reads key head `j
 * % keys`; its `width * width` matrix sits from `cells + j * width * width`, starting from zeros
 * where `cold` is `true`. Each of `count` rows, in order, decays and corrects every matrix row and
 * writes its dot product with the query, scaled by `1 / √width` rounded to single precision, at
 * `destination.offset + t * destination.spacing + j * width`. Each dot product sums column `k` into
 * lane `k % 4` and reduces the lanes as `(0 + 1) + (2 + 3)`, as the CPU's does; `width` is a
 * multiple of 4. Offsets count the state's elements.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param options - The projection rows' offset, the matrices' offset, the outputs' offset and
 * spacing, the row count, the key and value heads, the head width, the row stride, and whether the
 * matrices start from zeros
 * @returns The pass
 *
 * @example
 * ```ts
 * buildRecurPass(limits, state, { rows, cells, destination: { offset, spacing: 4096 }, count: 1, keys: 16, values: 16, width: 128, stride: 8224, cold: false }).program // 'recur'
 * ```
 */
export function buildRecurPass(
	limits: DeviceLimits,
	state: PassBinding,
	options: {
		readonly rows: number
		readonly cells: number
		readonly destination: { readonly offset: number; readonly spacing: number }
		readonly count: number
		readonly keys: number
		readonly values: number
		readonly width: number
		readonly stride: number
		readonly cold: boolean
	},
): PassDispatch {
	const { rows, cells, destination, count, keys, values, width, stride, cold } = options
	return {
		program: 'recur',
		bindings: [state],
		groups: computePassGroups(Math.ceil((values * width) / PASS_WORKGROUP), limits),
		parameters: [
			rows,
			cells,
			destination.offset,
			destination.spacing,
			count,
			keys,
			values,
			width,
			stride,
			cold ? 1 : 0,
			readFloatBits(1 / Math.sqrt(width)),
		],
	}
}

/**
 * Builds the `pool` pass that writes the mean of `count` rows, each RMS-normalized and multiplied by
 * one gain, as a forward's `embed` pools its final-normalized rows.
 *
 * @remarks
 * One workgroup reads the rows end to end from `source` and writes the `width` means from
 * `destination`, which must not overlap them. `gain` counts bytes in the weights' buffer, and every
 * other offset counts the state's elements.
 *
 * @param limits - The device's limits
 * @param state - The state's binding
 * @param gain - The byte offset of the `width` gains
 * @param options - The rows' offset, their count, their width, the epsilon, and the means' offset
 * @returns The pass
 *
 * @example
 * ```ts
 * buildPoolPass(limits, state, gain, { source: residual, count: 12, width: 1024, epsilon, destination: logits }).program // 'pool'
 * ```
 */
export function buildPoolPass(
	limits: DeviceLimits,
	state: PassBinding,
	gain: number,
	options: {
		readonly source: number
		readonly count: number
		readonly width: number
		readonly epsilon: number
		readonly destination: number
		readonly buffer?: number
	},
): PassDispatch {
	const { source, count, width, epsilon, destination, buffer = 1 } = options
	const [binding, offset] = buildPassBinding(buffer, gain, gain + 4 * width, limits)
	return {
		program: 'pool',
		bindings: [state, binding],
		groups: [1, 1, 1],
		parameters: [source, count, width, offset / 4, readFloatBits(epsilon), destination],
	}
}

/**
 * Computes the byte offset of the rotary table in a pass plan's weights buffer: the first multiple of
 * the device's alignment at or after the weights' bytes.
 *
 * @param input - The plan's input
 * @returns The byte offset
 *
 * @example
 * ```ts
 * computePassTable(input) % input.limits.alignment // 0
 * ```
 */
export function computePassTable(input: PassPlanInput): number {
	const { architecture, weights, limit, limits } = input
	return alignOffset(
		weights.length - computeMemoryLayout(architecture, limit).weights,
		limits.alignment,
	)
}

/**
 * Computes the rotary table a `rotate` pass reads: for each cache row and each pair of a head's
 * rotary elements, the cosine and the sine of its angle, in single precision.
 *
 * @remarks
 * Each pair takes its value of a text token's position as an attention mixer takes it: a pair whose
 * `computeRotaryAxes` axis is the fourth turns by position 0, and every other pair by the row. The
 * values are `computeRotaryTable`'s, each rounded once.
 *
 * @param architecture - The decoder's shape
 * @param limit - The most cache rows one forward holds
 * @returns `limit * rotary` values: row `r`'s pair `p` holds its cosine at `2 * (r * rotary / 2 + p)`
 * and its sine after it
 *
 * @example
 * ```ts
 * computeRotaryImage(architecture, 128).length === 128 * architecture.rotary // true
 * ```
 */
export function computeRotaryImage(
	architecture: Architecture,
	limit: number,
): Float32Array<ArrayBuffer> {
	const pairs = architecture.rotary / 2
	const table = computeRotaryTable(architecture, limit)
	const axes = computeRotaryAxes(architecture)
	return Float32Array.from({ length: limit * architecture.rotary }, (_, at) => {
		const index = Math.floor(at / 2)
		const slot = Math.floor(index / pairs)
		const pair = index - slot * pairs
		const value = (axes[pair] ?? 3) === 3 ? 0 : slot
		return table[2 * (value * pairs + pair) + (at % 2)] ?? 0
	})
}

/**
 * Repacks a run of `Q8_0` blocks into the layout a pass program reads: every block's 32 codes, block
 * after block, then every block's half scale, in the run's own bytes.
 *
 * @remarks
 * Bytes move unchanged, so the repacked run holds as many bytes as the run, and a row of `columns`
 * codes starts on a 32-byte boundary of it.
 *
 * @param bytes - The run's blocks, 34 bytes each
 * @returns A fresh array of the repacked bytes
 *
 * @example
 * ```ts
 * repackQ8_0Run(blocks).length === blocks.length // true
 * ```
 */
export function repackQ8_0Run(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
	const { elements, bytes: size } = GGUF_BLOCKS.Q8_0
	const blocks = Math.floor(bytes.length / size)
	const codes = blocks * elements
	return Uint8Array.from({ length: blocks * size }, (_, at) =>
		at < codes
			? (bytes[Math.floor(at / elements) * size + 2 + (at % elements)] ?? 0)
			: (bytes[Math.floor((at - codes) / 2) * size + ((at - codes) % 2)] ?? 0),
	)
}

/**
 * Builds the bytes of a pass plan's weights buffer from the kernel memory's: its weights, each `Q8_0`
 * run repacked by `repackQ8_0Run`, then the rotary table where the base runs an attention block.
 *
 * @remarks
 * Every weight keeps its byte offset from the memory's `weights` byte, so a `WeightLayout` offset
 * less that byte counts the buffer's bytes. The table, `computeRotaryImage`'s values, starts at
 * `computePassTable`. The plan's state buffer starts as zeros, and the forward writes its token ids.
 *
 * @param memory - The kernel memory's bytes, its weights in place
 * @param input - The plan's input
 * @returns A fresh array of the buffer's bytes, as long as the plan's second buffer
 *
 * @example
 * ```ts
 * buildPassWeights(new Uint8Array(memory.buffer), input).length === planPasses(input).buffers[1] // true
 * ```
 */
export function buildPassWeights(
	memory: Uint8Array,
	input: PassPlanInput,
): Uint8Array<ArrayBuffer> {
	const { architecture, weights, limit } = input
	const { dimension, queries, head, width, delta } = architecture
	const base = computeMemoryLayout(architecture, limit).weights
	const table = computePassTable(input)
	const attention = weights.blocks.some((block) => block.mixer === 'attention')
	const image = attention ? computeRotaryImage(architecture, limit) : new Float32Array(0)
	const inner = (delta?.values ?? 0) * (delta?.head ?? 0)
	const runs: ReadonlyArray<readonly [run: MatrixLayout, columns: number]> = [
		[weights.embedding, dimension],
		...(weights.output === undefined ? [] : [[weights.output, dimension] as const]),
		...weights.blocks.flatMap((block): ReadonlyArray<readonly [MatrixLayout, number]> => [
			...block.projection.map((run) => [run, dimension] as const),
			[block.output, block.mixer === 'attention' ? queries * head : inner],
			...block.gate.map((run) => [run, dimension] as const),
			[block.down, width],
		]),
	]
	const bytes = new Uint8Array(table + image.byteLength)
	bytes.set(memory.subarray(base, weights.length))
	for (const [run, columns] of runs) {
		if (run.format !== 'Q8_0') continue
		const size = (run.rows * columns * GGUF_BLOCKS.Q8_0.bytes) / GGUF_BLOCKS.Q8_0.elements
		bytes.set(repackQ8_0Run(memory.subarray(run.offset, run.offset + size)), run.offset - base)
	}
	bytes.set(new Uint8Array(image.buffer), table)
	return bytes
}

/**
 * Computes the aligned byte offsets of the rank scratch region and every LoRA adapter pair's `down`
 * and `up` weight matrices inside device buffer 2.
 *
 * @remarks
 * Places the `h` scratch region at byte 0 with room for `limit * maxRank` single-precision values,
 * then places each pair's `down` (`[rank, columns]`) and `up` (`[rows, rank]`) matrices in
 * `adapter.pairs` order, every region aligned to `alignment` bytes.
 *
 * @param adapter - The LoRA adapter whose pairs buffer 2 holds
 * @param limit - The backbone's state limit in rows
 * @param alignment - The device's storage buffer offset alignment in bytes
 * @returns The frozen buffer 2 layout
 *
 * @example
 * ```ts
 * const layout = computePassAdapterLayout(adapter, 128, 256)
 * layout.scratch // 0
 * ```
 */
export function computePassAdapterLayout(
	adapter: AdapterInterface,
	limit: number,
	alignment: number,
): PassAdapterLayout {
	const maxRank = Math.max(1, ...adapter.pairs.map((pair) => pair.rank))
	const scratchBytes = alignOffset(Math.max(16, 4 * limit * maxRank), alignment)
	const spans = adapter.pairs.map(
		(pair) =>
			[
				alignOffset(pair.down.byteLength, alignment),
				alignOffset(pair.up.byteLength, alignment),
			] as const,
	)
	const pairs = spans.map(([downSpan], index): PassAdapterPair => {
		const prior = spans
			.slice(0, index)
			.reduce((total, [downBytes, upBytes]) => total + downBytes + upBytes, scratchBytes)
		return Object.freeze({ down: prior, up: prior + downSpan })
	})
	const length = spans.reduce(
		(total, [downBytes, upBytes]) => total + downBytes + upBytes,
		scratchBytes,
	)
	return Object.freeze({
		scratch: 0,
		pairs: Object.freeze(pairs),
		length,
	})
}

/**
 * Packs a LoRA adapter's `down` and `up` single-precision weight matrices behind its zeroed rank
 * scratch region for upload into device buffer 2.
 *
 * @param adapter - The LoRA adapter to pack
 * @param limit - The backbone's state limit in rows
 * @param limits - The device's limits whose `alignment` aligns every region
 * @returns A fresh byte array whose length equals `computePassAdapterLayout(...).length`
 *
 * @example
 * ```ts
 * const bytes = buildPassAdapter(adapter, 128, limits)
 * bytes.length === computePassAdapterLayout(adapter, 128, limits.alignment).length // true
 * ```
 */
export function buildPassAdapter(
	adapter: AdapterInterface,
	limit: number,
	limits: DeviceLimits,
): Uint8Array<ArrayBuffer> {
	const layout = computePassAdapterLayout(adapter, limit, limits.alignment)
	const bytes = new Uint8Array(layout.length)
	for (const [index, pair] of adapter.pairs.entries()) {
		const offsets = layout.pairs[index]
		if (offsets === undefined) continue
		bytes.set(
			new Uint8Array(pair.down.buffer, pair.down.byteOffset, pair.down.byteLength),
			offsets.down,
		)
		bytes.set(new Uint8Array(pair.up.buffer, pair.up.byteOffset, pair.up.byteLength), offsets.up)
	}
	return bytes
}

/**
 * Builds the `lora` project and accumulate passes for every pair of `adapter` matching a decoder
 * layer and its projection slices.
 *
 * @remarks
 * Emits no pass when `adapter` is undefined, `adapter.scale === 0`, or `count === 0`. For each
 * matched pair with non-zero effective factor `scale * (alpha / rank)`, emits one `project`
 * dispatch computing `h = x * A^T` into buffer 2 scratch followed by one `accumulate` dispatch
 * adding `factor * (h * B^T)` into the slice of buffer 0 (`state`).
 *
 * @param limits - The device's limits
 * @param state - The state's binding (buffer 0)
 * @param adapter - Optional active LoRA adapter
 * @param adapterLayout - Buffer 2 layout computed by `computePassAdapterLayout`
 * @param layer - Zero-based decoder block index
 * @param slices - Target stems paired with their `(input, output, stride)` element offsets in buffer 0
 * @param count - Number of token rows in the pass
 * @returns The LoRA passes, in dispatch order
 *
 * @example
 * ```ts
 * buildLoraPasses(limits, state, adapter, adapterLayout, 0, [['ffn_gate', 0, 16, 32]], 1)
 * ```
 */
export function buildLoraPasses(
	limits: DeviceLimits,
	state: PassBinding,
	adapter: AdapterInterface | undefined,
	adapterLayout: PassAdapterLayout | undefined,
	layer: number,
	slices: ReadonlyArray<
		readonly [target: AdapterTarget, input: number, output: number, stride: number]
	>,
	count: number,
): readonly PassDispatch[] {
	if (adapter === undefined || adapterLayout === undefined || adapter.scale === 0 || count === 0) {
		return []
	}
	const binding: PassBinding = { buffer: 2, offset: 0, size: adapterLayout.length }
	return slices.flatMap(([target, input, output, stride]): readonly PassDispatch[] => {
		const index = adapter.pairs.findIndex(
			(candidate) => candidate.layer === layer && candidate.target === target,
		)
		const pair = index === -1 ? undefined : adapter.pairs[index]
		const offsets = index === -1 ? undefined : adapterLayout.pairs[index]
		if (pair === undefined || offsets === undefined) return []
		const factor = adapter.scale * (pair.alpha / pair.rank)
		if (factor === 0) return []
		return [
			{
				program: 'lora',
				bindings: [state, binding],
				groups: computePassGroups(count * pair.rank, limits),
				parameters: [
					0,
					offsets.down / 4,
					adapterLayout.scratch / 4,
					input,
					pair.columns,
					pair.rows,
					pair.columns,
					pair.rank,
					count,
					0,
				],
			},
			{
				program: 'lora',
				bindings: [state, binding],
				groups: computePassGroups(Math.ceil((count * pair.rows) / PASS_WORKGROUP), limits),
				parameters: [
					1,
					offsets.up / 4,
					adapterLayout.scratch / 4,
					output,
					stride,
					pair.rows,
					pair.columns,
					pair.rank,
					count,
					readFloatBits(factor),
				],
			},
		]
	})
}

/**
 * Computes aligned byte offsets for every replacement tensor in a full-rank `SectionInterface`
 * packed into a dedicated GPU section buffer.
 *
 * @param patch - The full-rank section patch to lay out
 * @param alignment - The device's storage buffer offset alignment in bytes
 * @returns The frozen section buffer layout
 *
 * @example
 * ```ts
 * computePassSectionLayout(patch, 256).length > 0 // true
 * ```
 */
export function computePassSectionLayout(
	patch: SectionInterface,
	alignment: number,
): PassSectionLayout {
	const entries = new Map<string, PassSectionEntry>()
	let cursor = 0
	for (let index = 0; index < patch.entries.length; index += 1) {
		const entry = patch.entries[index]
		if (entry === undefined) continue
		const key = entry.layer === undefined ? `top:${entry.target}` : `${entry.layer}:${entry.target}`
		const size = entry.values.byteLength
		entries.set(
			key,
			Object.freeze({
				offset: cursor,
				size,
				rows: entry.rows,
				columns: entry.columns,
			}),
		)
		cursor += alignOffset(Math.max(16, size), alignment)
	}
	return Object.freeze({
		entries,
		length: Math.max(16, cursor),
	})
}

/**
 * Packs every replacement `F32` tensor of a full-rank `SectionInterface` into a byte array matching
 * `computePassSectionLayout`.
 *
 * @param patch - The full-rank section patch to pack
 * @param limits - The device's limits whose `alignment` aligns each tensor
 * @returns Packed section weight bytes ready for `queue.writeBuffer`
 *
 * @example
 * ```ts
 * buildPassSection(patch, limits).length === computePassSectionLayout(patch, limits.alignment).length // true
 * ```
 */
export function buildPassSection(
	patch: SectionInterface,
	limits: DeviceLimits,
): Uint8Array<ArrayBuffer> {
	const layout = computePassSectionLayout(patch, limits.alignment)
	const bytes = new Uint8Array(layout.length)
	for (const entry of patch.entries) {
		const key = entry.layer === undefined ? `top:${entry.target}` : `${entry.layer}:${entry.target}`
		const placed = layout.entries.get(key)
		if (placed === undefined) continue
		bytes.set(
			new Uint8Array(entry.values.buffer, entry.values.byteOffset, entry.values.byteLength),
			placed.offset,
		)
	}
	return bytes
}

/**
 * Builds the two-pass GPU `select` dispatches for greedy argmax (`limit = 1`, `8` B readback) or
 * bounded top-k selection (`limit <= 64`, `<= 512` B readback) with exact lowest-token-id tie order.
 *
 * @param limits - The device's limits
 * @param state - The state's binding (buffer 0)
 * @param options - Source logits element offset, scratch offset, destination offset, vocabulary
 * length, and top-k candidate limit (`1` to `PASS_SELECT_LIMIT`)
 * @returns Two `select` passes in dispatch order
 *
 * @example
 * ```ts
 * buildSelectPasses(limits, state, { source: 0, scratch: 1024, destination: 2048, length: 256, limit: 1 }).length // 2
 * ```
 */
export function buildSelectPasses(
	limits: DeviceLimits,
	state: PassBinding,
	options: {
		readonly source: number
		readonly scratch: number
		readonly destination: number
		readonly length: number
		readonly limit: number
	},
): readonly PassDispatch[] {
	const { source, scratch, destination, length, limit } = options
	if (!matchesCount(limit, 1) || limit > PASS_SELECT_LIMIT) {
		throw new InferError(
			`A GPU top-k select pass admits a limit from 1 to ${PASS_SELECT_LIMIT}; it received ${renderNumber(limit)}.`,
			{ code: 'ARGUMENT', context: { limit } },
		)
	}
	if (!matchesCount(length, 1)) {
		throw new InferError(
			`A GPU top-k select pass needs a positive vocabulary length; it received ${renderNumber(length)}.`,
			{ code: 'ARGUMENT', context: { length } },
		)
	}
	const k = Math.min(limit, length)
	const maxBlocks = k === 1 ? 256 : 64
	const blocks = Math.min(maxBlocks, Math.max(1, Math.ceil(length / 256)), limits.groups)
	const pass1Mode = k === 1 ? 0 : 2
	const pass2Mode = k === 1 ? 1 : 3
	return [
		{
			program: 'select',
			bindings: [state],
			groups: [blocks, 1, 1],
			parameters: [pass1Mode, source, scratch, destination, length, k, blocks],
		},
		{
			program: 'select',
			bindings: [state],
			groups: [1, 1, 1],
			parameters: [pass2Mode, source, scratch, destination, length, k, blocks],
		},
	]
}

/**
 * Builds the `transpose` (`dX += dY @ W`) backward passes for one quantized or floating-point base
 * matrix run, selecting the 2D `32x32` tiled GEMM from `PASS_GEMM_MIN` rows upward.
 *
 * @param limits - The device's limits
 * @param state - The activation/gradient buffer binding (buffer 0)
 * @param run - The base matrix layout (offset relative to its weights buffer)
 * @param options - Columns, row count, upstream `dY` offset/stride, destination `dX` offset/stride,
 * accumulate flag, and optional buffer index (default `1`)
 * @returns The transpose passes, in part order
 *
 * @example
 * ```ts
 * buildTransposePasses(limits, state, run, { columns: 64, count: 4, source: { offset: 0, stride: 32 }, destination: { offset: 128, stride: 64 }, accumulate: false })
 * ```
 */
export function buildTransposePasses(
	limits: DeviceLimits,
	state: PassBinding,
	run: MatrixLayout,
	options: {
		readonly columns: number
		readonly count: number
		readonly source: { readonly offset: number; readonly stride: number }
		readonly destination: { readonly offset: number; readonly stride: number }
		readonly accumulate: boolean
		readonly buffer?: number
	},
): readonly PassDispatch[] {
	const { columns, count, source, destination, accumulate, buffer = 1 } = options
	const tiled = count >= PASS_GEMM_MIN
	return buildMatrixParts(limits, run, columns, 0, buffer).map(
		([first, rows, bindings, offsets], partIndex): PassDispatch => ({
			program: 'transpose',
			format: run.format,
			bindings: [state, ...bindings],
			groups: tiled
				? [Math.ceil(columns / PASS_GEMM_TILE), Math.ceil(count / PASS_GEMM_TILE), 1]
				: computePassGroups(Math.ceil((count * columns) / PASS_WORKGROUP), limits),
			parameters: [
				offsets[0] ?? 0,
				offsets[1] ?? 0,
				rows,
				columns,
				source.offset + first,
				source.stride,
				destination.offset,
				destination.stride,
				count,
				accumulate || partIndex > 0 ? 1 : 0,
			],
		}),
	)
}

/**
 * Builds one 2D `32x32` tiled `outer` gradient accumulation pass computing
 * `target[r, c] += scale * sum_t left[t, r] * right[t, c]`.
 *
 * @param limits - The device's limits
 * @param state - The activation/upstream buffer binding (binding 0)
 * @param target - The parameter gradient buffer binding (binding 1)
 * @param options - Left and right offsets/strides, target element offset, output rows/columns,
 * token count, scalar factor, and accumulate flag
 * @returns The outer-product pass dispatch
 *
 * @example
 * ```ts
 * buildOuterPass(limits, state, target, { left: { offset: 0, stride: 16 }, right: { offset: 64, stride: 16 }, destination: 0, rows: 16, columns: 16, count: 4, scale: 1, accumulate: true }).program // 'outer'
 * ```
 */
export function buildOuterPass(
	limits: DeviceLimits,
	state: PassBinding,
	target: PassBinding,
	options: {
		readonly left: { readonly offset: number; readonly stride: number }
		readonly right: { readonly offset: number; readonly stride: number }
		readonly destination: number
		readonly rows: number
		readonly columns: number
		readonly count: number
		readonly scale: number
		readonly accumulate: boolean
	},
): PassDispatch {
	const { left, right, destination, rows, columns, count, scale, accumulate } = options
	const gx = Math.ceil(rows / PASS_GEMM_TILE)
	const gy = Math.ceil(columns / PASS_GEMM_TILE)
	if (gx > limits.groups || gy > limits.groups) {
		throw new InferError(
			`An outer gradient pass of ${rows}x${columns} passes the device's ${limits.groups} workgroups on an axis.`,
			{ code: 'DEVICE', context: { rows, columns, groups: limits.groups } },
		)
	}
	return {
		program: 'outer',
		bindings: [state, target],
		groups: [gx, gy, 1],
		parameters: [
			left.offset,
			left.stride,
			right.offset,
			right.stride,
			destination,
			rows,
			columns,
			count,
			readFloatBits(scale),
			accumulate ? 1 : 0,
		],
	}
}

/**
 * Builds the three on-device `adamw` passes (`norm`, `reduce`, `update`) for global-L2-norm-clipped
 * decoupled AdamW over contiguous parameter/gradient/moment slabs.
 *
 * @param limits - The device's limits
 * @param bindings - The five storage bindings (`params`, `grads`, `firsts`, `seconds`, `scalars`)
 * @param options - Total active parameter count, update hyperparameters, gradient scale, and slices
 * with their deterministic per-slot `localStep` for bias correction
 * @returns The `adamw` passes in dispatch order
 *
 * @example
 * ```ts
 * buildAdamWPasses(limits, bindings, { total: 64, update, gradScale: 1, slices: [{ offset: 0, length: 64, localStep: 1 }] }).length // 3
 * ```
 */
export function buildAdamWPasses(
	limits: DeviceLimits,
	bindings: readonly [
		params: PassBinding,
		grads: PassBinding,
		firsts: PassBinding,
		seconds: PassBinding,
		scalars: PassBinding,
	],
	options: {
		readonly total: number
		readonly update: OptimizerStep
		readonly gradScale: number
		readonly slices: ReadonlyArray<{
			readonly offset: number
			readonly length: number
			readonly localStep: number
		}>
	},
): readonly PassDispatch[] {
	const { total, update, gradScale, slices } = options
	const blocks = Math.min(256, Math.max(1, Math.ceil(total / PASS_WORKGROUP)), limits.groups)
	const gradScaleBits = readFloatBits(gradScale)
	const clipBits = readFloatBits(update.clip)
	const rateBits = readFloatBits(update.rate)
	const decayBits = readFloatBits(update.decay)
	const beta1Bits = readFloatBits(update.first)
	const beta2Bits = readFloatBits(update.second)
	const epsilonBits = readFloatBits(update.epsilon)
	return [
		{
			program: 'adamw',
			bindings,
			groups: [blocks, 1, 1],
			parameters: [0, 0, total, blocks, gradScaleBits, clipBits, 0, 0, 0, 0, 0, 0, 0],
		},
		{
			program: 'adamw',
			bindings,
			groups: [1, 1, 1],
			parameters: [1, 0, total, blocks, gradScaleBits, clipBits, 0, 0, 0, 0, 0, 0, 0],
		},
		...slices.map((slice): PassDispatch => {
			const corr1 = 1 - update.first ** slice.localStep
			const corr2 = 1 - update.second ** slice.localStep
			return {
				program: 'adamw',
				bindings,
				groups: computePassGroups(Math.ceil(slice.length / PASS_WORKGROUP), limits),
				parameters: [
					2,
					slice.offset,
					slice.length,
					blocks,
					gradScaleBits,
					clipBits,
					rateBits,
					decayBits,
					beta1Bits,
					beta2Bits,
					readFloatBits(corr1),
					readFloatBits(corr2),
					epsilonBits,
				],
			}
		}),
	]
}

/**
 * Rewrites a WGSL pass source with optional `'subgroups'` (`subgroupAdd` / `subgroupMax`) and
 * `'shader-f16'` (`vec4<f16>` tile staging with strictly `f32` accumulators) accelerations while
 * preserving the fallback workgroup-tree source verbatim when features are disabled.
 *
 * @param source - The base WGSL source
 * @param entry - The entry point name
 * @param features - Optional enabled shader features
 * @returns The compiled WGSL source ready for `createShaderModule`
 *
 * @example
 * ```ts
 * compilePassShader(PASS_SOURCES.normalize, 'main', { subgroups: true, f16: false }).includes('enable subgroups;') // true
 * ```
 */
export function compilePassShader(
	source: string,
	entry: string,
	features?: Partial<ShaderFeatures>,
): string {
	const useSubgroups = features?.subgroups === true
	const useF16 = features?.f16 === true
	if (!useSubgroups && !useF16) return source
	const withF16 =
		useF16 && entry === 'tile32' && source.includes(MULTIPLY_PARTS.tile32)
			? source.replace(MULTIPLY_PARTS.tile32, MULTIPLY_PARTS.tile32F16)
			: source
	const f16Active = withF16 !== source
	const peakOriginal = `fn peakPartials(local: u32, value: f32) -> f32 {
	partials[local] = value;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			partials[local] = max(partials[local], partials[local + span]);
		}
		workgroupBarrier();
	}
	let peak = partials[0];
	workgroupBarrier();
	return peak;
}`
	const peakSubgroup = `fn peakPartials(local: u32, sgLane: u32, value: f32) -> f32 {
	let sgMax = subgroupMax(value);
	partials[local] = select(-3.4028234663852886e38, sgMax, sgLane == 0u);
	workgroupBarrier();
	if (local == 0u) {
		var peak = -3.4028234663852886e38;
		for (var i = 0u; i < 64u; i += 1u) {
			peak = max(peak, partials[i]);
		}
		partials[0] = peak;
	}
	workgroupBarrier();
	let peak = partials[0];
	workgroupBarrier();
	return peak;
}`
	const compiled = !useSubgroups
		? withF16
		: withF16.includes(PASS_FRAGMENTS.sum)
			? withF16
					.replace(PASS_FRAGMENTS.sum, PASS_FRAGMENTS.sumSubgroup)
					.replaceAll(
						'@builtin(local_invocation_index) local: u32',
						'@builtin(local_invocation_index) local: u32, @builtin(subgroup_invocation_id) sgLane: u32',
					)
					.replaceAll('sumPartials(local, ', 'sumPartials(local, sgLane, ')
			: entry === 'decode' && withF16.includes(MULTIPLY_PARTS.reduce)
				? withF16
						.replace(MULTIPLY_PARTS.reduce, MULTIPLY_PARTS.reduceSubgroup)
						.replace(
							'fn decode(\n\t@builtin(local_invocation_index) local: u32,',
							'fn decode(\n\t@builtin(local_invocation_index) local: u32,\n\t@builtin(subgroup_invocation_id) sgLane: u32,\n\t@builtin(subgroup_size) sgSize: u32,',
						)
						.replaceAll(
							'writeRow(local, live, sum, ',
							'writeRow(local, sgLane, sgSize, live, sum, ',
						)
				: withF16.includes(peakOriginal)
					? withF16
							.replace(peakOriginal, peakSubgroup)
							.replaceAll(
								'@builtin(local_invocation_index) local: u32',
								'@builtin(local_invocation_index) local: u32, @builtin(subgroup_invocation_id) sgLane: u32',
							)
							.replaceAll('peakPartials(local, ', 'peakPartials(local, sgLane, ')
					: withF16
	const subgroupsActive = compiled !== withF16
	const prefix = [
		...(f16Active ? ['enable f16;'] : []),
		...(subgroupsActive ? ['enable subgroups;'] : []),
	]
	return prefix.length === 0 ? compiled : `${prefix.join('\n')}\n${compiled}`
}

/**
 * Picks the WGSL source and the entry point that run a pass, applying optional shader feature flags.
 *
 * @remarks
 * A `multiply` pass runs its format's `MULTIPLY_SOURCES` entry, `decode` below `PASS_GEMM_MIN`
 * activation rows and `tile32` from there; a `transpose` pass runs its format's `TRANSPOSE_SOURCES`
 * entry (`decode` below `PASS_GEMM_MIN` and `tile32` from there); an `embed` pass runs its format's
 * `EMBED_SOURCES` entry; a `lora` pass runs `PASS_SOURCES.lora` with entry `project` when its first
 * parameter is 0 and `accumulate` otherwise; a `select` pass runs `argmax1`/`argmax2`/`topk1`/`topk2`
 * by mode; an `adamw` pass runs `norm`/`reduce`/`update` by mode; a `rotate` pass runs `main`,
 * `inverse`, or `shift` by its optional tenth parameter; every other pass runs its program's
 * `PASS_SOURCES` entry with entry `main`. Thrown with the `ARGUMENT` code when a `multiply`,
 * `transpose`, or `embed` pass names no format.
 *
 * @param dispatch - The pass
 * @param features - Optional WebGPU shader feature flags (`subgroups`, `f16`)
 * @returns The source and the entry point's name
 *
 * @example
 * ```ts
 * resolvePassShader({ program: 'add', bindings, groups: [1, 1, 1], parameters: [0, 64, 64] })[1] // 'main'
 * ```
 */
export function resolvePassShader(
	dispatch: PassDispatch,
	features?: Partial<ShaderFeatures>,
): readonly [source: string, entry: string] {
	const { program, format, parameters } = dispatch
	if (program === 'multiply' || program === 'embed' || program === 'transpose') {
		if (format === undefined) {
			throw new InferError(`A ${program} pass names no weight format.`, {
				code: 'ARGUMENT',
				context: { program },
			})
		}
		if (program === 'multiply') {
			const count = parameters[7] ?? 0
			const entry = count < PASS_GEMM_MIN ? 'decode' : count < PASS_GEMM_TILE ? 'tile32' : 'tile'
			return [compilePassShader(MULTIPLY_SOURCES[format], entry, features), entry]
		}
		if (program === 'transpose') {
			const entry = (parameters[8] ?? 0) < PASS_GEMM_MIN ? 'decode' : 'tile32'
			return [compilePassShader(TRANSPOSE_SOURCES[format], entry, features), entry]
		}
		return [EMBED_SOURCES[format], 'main']
	}
	if (program === 'lora') {
		const entry = (parameters[0] ?? 0) === 0 ? 'project' : 'accumulate'
		return [compilePassShader(PASS_SOURCES.lora, entry, features), entry]
	}
	if (program === 'select') {
		const mode = parameters[0] ?? 0
		const entry = mode === 0 ? 'argmax1' : mode === 1 ? 'argmax2' : mode === 2 ? 'topk1' : 'topk2'
		return [PASS_SOURCES.select, entry]
	}
	if (program === 'adamw') {
		const mode = parameters[0] ?? 0
		const entry = mode === 0 ? 'norm' : mode === 1 ? 'reduce' : 'update'
		return [compilePassShader(PASS_SOURCES.adamw, entry, features), entry]
	}
	if (program === 'rotate') {
		const mode = parameters[9] ?? 0
		const entry = mode === 1 ? 'inverse' : mode === 2 ? 'shift' : 'main'
		return [PASS_SOURCES.rotate, entry]
	}
	return [compilePassShader(PASS_SOURCES[program], 'main', features), 'main']
}

/**
 * Builds the passes of one attention block's mixer, as an `AttentionMixer` mixes: the attention
 * normalization, the fused projection, each query head's gate, the query and key normalizations, the
 * rotations, the key and value rows cached, the attention pass, the gated output, the output
 * projection, and the residual sum.
 *
 * @remarks
 * The gate and the query and key normalizations run where the family's `ARCHITECTURE_FAMILIES` entry
 * names them. A gated family's query heads stay beside their gates, `2 * head` apart, where the CPU
 * moves them together, so the device keeps the CPU's values in its own layout. Thrown with the
 * `ARGUMENT` code when `layer` is no attention block of the weights.
 *
 * @param input - The plan's input
 * @param layer - The block
 * @returns The passes, in dispatch order
 *
 * @example
 * ```ts
 * buildAttentionPasses(input, 3).at(-1)?.program // 'add'
 * ```
 */
export function buildAttentionPasses(input: PassPlanInput, layer: number): readonly PassDispatch[] {
	const { architecture, weights, limit, limits, count, past } = input
	const { family, dimension, queries, groups, head, rotary, epsilon } = architecture
	const { gated, normed, interleaved } = ARCHITECTURE_FAMILIES[family]
	const layout = computeMemoryLayout(architecture, limit)
	const block = weights.blocks[layer]
	const cache = layout.blocks[layer]
	if (block?.mixer !== 'attention' || cache?.mixer !== 'attention') {
		throw new InferError(`Block ${layer} is no attention block of the weights.`, {
			code: 'ARGUMENT',
			context: { layer },
		})
	}
	const base = layout.weights
	const state: PassBinding = { buffer: 0, offset: 0, size: base }
	const projection = computeProjection(architecture)
	const width = queries * head
	const span = groups * head
	const keyed = (gated ? 2 : 1) * width
	const pitch = (gated ? 2 : 1) * head
	const projected = layout.activations + layout.projected
	const residual = layout.activations + layout.residual
	const normedRows = layout.activations + layout.normed
	const attended = layout.activations + layout.attended
	const gates = layout.activations + layout.gates
	const table = computePassTable(input)
	const activeAdapter =
		input.adapter !== undefined && input.adapter.scale !== 0 ? input.adapter : undefined
	const adapterLayout =
		activeAdapter === undefined
			? undefined
			: computePassAdapterLayout(activeAdapter, limit, limits.alignment)
	const sectionLayout =
		input.patch === undefined ? undefined : computePassSectionLayout(input.patch, limits.alignment)
	const sectionBuffer = activeAdapter === undefined ? 2 : 3
	const attnNormPatch = sectionLayout?.entries.get(`${layer}:attn_norm`)
	const qPatch = sectionLayout?.entries.get(`${layer}:attn_q`)
	const kPatch = sectionLayout?.entries.get(`${layer}:attn_k`)
	const vPatch = sectionLayout?.entries.get(`${layer}:attn_v`)
	const qNormPatch = sectionLayout?.entries.get(`${layer}:attn_q_norm`)
	const kNormPatch = sectionLayout?.entries.get(`${layer}:attn_k_norm`)
	const outPatch = sectionLayout?.entries.get(`${layer}:attn_output`)
	const allProjPatched = qPatch !== undefined && kPatch !== undefined && vPatch !== undefined
	return [
		buildNormalizePass(limits, state, attnNormPatch?.offset ?? block.attention - base, {
			width: dimension,
			epsilon,
			count,
			heads: 1,
			source: { offset: residual, stride: dimension, pitch: dimension },
			destination: { offset: normedRows, stride: dimension, pitch: dimension },
			...(attnNormPatch === undefined ? {} : { buffer: sectionBuffer }),
		}),
		...(allProjPatched
			? []
			: block.projection.flatMap((run, index) =>
					buildMultiplyPasses(
						limits,
						state,
						{ ...run, offset: run.offset - base },
						{
							columns: dimension,
							count,
							source: normedRows,
							destination: {
								offset:
									projected +
									block.projection.slice(0, index).reduce((sum, prior) => sum + prior.rows, 0),
								stride: projection,
							},
						},
					),
				)),
		...(qPatch === undefined
			? []
			: buildMultiplyPasses(
					limits,
					state,
					{ offset: qPatch.offset, format: 'F32', rows: qPatch.rows },
					{
						columns: dimension,
						count,
						source: normedRows,
						destination: { offset: projected, stride: projection },
						buffer: sectionBuffer,
					},
				)),
		...(kPatch === undefined
			? []
			: buildMultiplyPasses(
					limits,
					state,
					{ offset: kPatch.offset, format: 'F32', rows: kPatch.rows },
					{
						columns: dimension,
						count,
						source: normedRows,
						destination: { offset: projected + keyed, stride: projection },
						buffer: sectionBuffer,
					},
				)),
		...(vPatch === undefined
			? []
			: buildMultiplyPasses(
					limits,
					state,
					{ offset: vPatch.offset, format: 'F32', rows: vPatch.rows },
					{
						columns: dimension,
						count,
						source: normedRows,
						destination: { offset: projected + keyed + span, stride: projection },
						buffer: sectionBuffer,
					},
				)),
		...buildLoraPasses(
			limits,
			state,
			activeAdapter,
			adapterLayout,
			layer,
			[
				['attn_q', normedRows, projected, projection],
				['attn_k', normedRows, projected + keyed, projection],
				['attn_v', normedRows, projected + keyed + span, projection],
			],
			count,
		),
		...(gated
			? [
					buildSigmoidPass(limits, state, {
						count,
						width,
						source: { offset: projected + head, stride: projection, span: head, pitch: 2 * head },
						destination: { offset: gates, stride: width },
					}),
				]
			: []),
		...(normed
			? [
					buildNormalizePass(limits, state, qNormPatch?.offset ?? (block.query ?? 0) - base, {
						width: head,
						epsilon,
						count,
						heads: queries,
						source: { offset: projected, stride: projection, pitch },
						destination: { offset: projected, stride: projection, pitch },
						...(qNormPatch === undefined ? {} : { buffer: sectionBuffer }),
					}),
					buildNormalizePass(limits, state, kNormPatch?.offset ?? (block.key ?? 0) - base, {
						width: head,
						epsilon,
						count,
						heads: groups,
						source: { offset: projected + keyed, stride: projection, pitch: head },
						destination: { offset: projected + keyed, stride: projection, pitch: head },
						...(kNormPatch === undefined ? {} : { buffer: sectionBuffer }),
					}),
				]
			: []),
		buildRotatePass(limits, state, table, {
			base: projected,
			stride: projection,
			heads: queries,
			pitch,
			pairs: rotary / 2,
			interleaved,
			past,
			count,
		}),
		buildRotatePass(limits, state, table, {
			base: projected + keyed,
			stride: projection,
			heads: groups,
			pitch: head,
			pairs: rotary / 2,
			interleaved,
			past,
			count,
		}),
		buildCopyPass(limits, state, {
			count,
			width: span,
			source: { offset: projected + keyed, stride: projection },
			destination: { offset: cache.keys + past * span, stride: span },
		}),
		buildCopyPass(limits, state, {
			count,
			width: span,
			source: { offset: projected + keyed + span, stride: projection },
			destination: { offset: cache.values + past * span, stride: span },
		}),
		buildAttendPass(limits, state, {
			query: { offset: projected, stride: projection, pitch },
			keys: cache.keys,
			values: cache.values,
			span,
			destination: { offset: attended, stride: width },
			past,
			count,
			heads: queries,
			ratio: queries / groups,
			width: head,
		}),
		...(gated
			? [buildScalePass(limits, state, { base: attended, factors: gates, length: count * width })]
			: []),
		...buildMultiplyPasses(
			limits,
			state,
			outPatch === undefined
				? { ...block.output, offset: block.output.offset - base }
				: { offset: outPatch.offset, format: 'F32', rows: outPatch.rows },
			{
				columns: width,
				count,
				source: attended,
				destination: { offset: normedRows, stride: dimension },
				...(outPatch === undefined ? {} : { buffer: sectionBuffer }),
			},
		),
		...buildLoraPasses(
			limits,
			state,
			activeAdapter,
			adapterLayout,
			layer,
			[['attn_output', attended, normedRows, dimension]],
			count,
		),
		buildAddPass(limits, state, { base: residual, source: normedRows, length: count * dimension }),
	]
}

/**
 * Builds the passes of one gated delta block's mixer, as a `DeltaMixer` mixes: the delta
 * normalization, the fused projection, the convolution, the unit query and key heads, the betas'
 * sigmoids, the alphas' decays, the delta rule, the gated normalization beside each token's gate, the
 * SwiGLU gate, the output projection, and the residual sum.
 *
 * @remarks
 * A plan from cache row 0 starts the block's window and matrices from zeros, as a forward from
 * position 0 clears them. Thrown with the `ARGUMENT` code when `layer` is no delta block of the
 * weights.
 *
 * @param input - The plan's input
 * @param layer - The block
 * @returns The passes, in dispatch order
 *
 * @example
 * ```ts
 * buildDeltaPasses(input, 0).some((pass) => pass.program === 'recur') // true
 * ```
 */
export function buildDeltaPasses(input: PassPlanInput, layer: number): readonly PassDispatch[] {
	const { architecture, weights, limit, limits, count, past } = input
	const { dimension, epsilon, delta } = architecture
	const layout = computeMemoryLayout(architecture, limit)
	const block = weights.blocks[layer]
	const cache = layout.blocks[layer]
	if (delta === undefined || block?.mixer !== 'delta' || cache?.mixer !== 'delta') {
		throw new InferError(`Block ${layer} is no delta block of the weights.`, {
			code: 'ARGUMENT',
			context: { layer },
		})
	}
	const { keys, values, head } = delta
	const base = layout.weights
	const state: PassBinding = { buffer: 0, offset: 0, size: base }
	const stride = computeDeltaProjection(delta)
	const channels = computeChannels(delta)
	const inner = values * head
	const projected = layout.activations + layout.projected
	const residual = layout.activations + layout.residual
	const normedRows = layout.activations + layout.normed
	const gatedRows = layout.activations + layout.gated
	const product = layout.activations + layout.product
	const betas = projected + channels + inner
	const outputs = { offset: gatedRows + inner, stride: 2 * inner, pitch: head }
	const cold = past === 0
	const activeAdapter =
		input.adapter !== undefined && input.adapter.scale !== 0 ? input.adapter : undefined
	const adapterLayout =
		activeAdapter === undefined
			? undefined
			: computePassAdapterLayout(activeAdapter, limit, limits.alignment)
	const sectionLayout =
		input.patch === undefined ? undefined : computePassSectionLayout(input.patch, limits.alignment)
	const sectionBuffer = activeAdapter === undefined ? 2 : 3
	const deltaNormPatch = sectionLayout?.entries.get(`${layer}:attn_norm`)
	const qkvPatch = sectionLayout?.entries.get(`${layer}:attn_qkv`)
	const gatePatch = sectionLayout?.entries.get(`${layer}:attn_gate`)
	const betaPatch = sectionLayout?.entries.get(`${layer}:ssm_beta`)
	const alphaPatch = sectionLayout?.entries.get(`${layer}:ssm_alpha`)
	const tapsPatch = sectionLayout?.entries.get(`${layer}:ssm_conv1d`)
	const biasPatch = sectionLayout?.entries.get(`${layer}:ssm_dt`)
	const decayPatch = sectionLayout?.entries.get(`${layer}:ssm_a`)
	const ssmNormPatch = sectionLayout?.entries.get(`${layer}:ssm_norm`)
	const outPatch = sectionLayout?.entries.get(`${layer}:ssm_out`)
	const allProjPatched =
		qkvPatch !== undefined &&
		gatePatch !== undefined &&
		betaPatch !== undefined &&
		alphaPatch !== undefined
	return [
		buildNormalizePass(limits, state, deltaNormPatch?.offset ?? block.delta - base, {
			width: dimension,
			epsilon,
			count,
			heads: 1,
			source: { offset: residual, stride: dimension, pitch: dimension },
			destination: { offset: normedRows, stride: dimension, pitch: dimension },
			...(deltaNormPatch === undefined ? {} : { buffer: sectionBuffer }),
		}),
		...(allProjPatched
			? []
			: block.projection.flatMap((run, index) =>
					buildMultiplyPasses(
						limits,
						state,
						{ ...run, offset: run.offset - base },
						{
							columns: dimension,
							count,
							source: normedRows,
							destination: {
								offset:
									projected +
									block.projection.slice(0, index).reduce((sum, prior) => sum + prior.rows, 0),
								stride,
							},
						},
					),
				)),
		...(qkvPatch === undefined
			? []
			: buildMultiplyPasses(
					limits,
					state,
					{ offset: qkvPatch.offset, format: 'F32', rows: qkvPatch.rows },
					{
						columns: dimension,
						count,
						source: normedRows,
						destination: { offset: projected, stride },
						buffer: sectionBuffer,
					},
				)),
		...(gatePatch === undefined
			? []
			: buildMultiplyPasses(
					limits,
					state,
					{ offset: gatePatch.offset, format: 'F32', rows: gatePatch.rows },
					{
						columns: dimension,
						count,
						source: normedRows,
						destination: { offset: projected + channels, stride },
						buffer: sectionBuffer,
					},
				)),
		...(betaPatch === undefined
			? []
			: buildMultiplyPasses(
					limits,
					state,
					{ offset: betaPatch.offset, format: 'F32', rows: betaPatch.rows },
					{
						columns: dimension,
						count,
						source: normedRows,
						destination: { offset: projected + channels + inner, stride },
						buffer: sectionBuffer,
					},
				)),
		...(alphaPatch === undefined
			? []
			: buildMultiplyPasses(
					limits,
					state,
					{ offset: alphaPatch.offset, format: 'F32', rows: alphaPatch.rows },
					{
						columns: dimension,
						count,
						source: normedRows,
						destination: { offset: projected + channels + inner + values, stride },
						buffer: sectionBuffer,
					},
				)),
		...buildLoraPasses(
			limits,
			state,
			activeAdapter,
			adapterLayout,
			layer,
			[
				['attn_qkv', normedRows, projected, stride],
				['attn_gate', normedRows, projected + channels, stride],
				['ssm_beta', normedRows, projected + channels + inner, stride],
				['ssm_alpha', normedRows, projected + channels + inner + values, stride],
			],
			count,
		),
		buildConvolvePass(limits, state, tapsPatch?.offset ?? block.taps - base, {
			rows: projected,
			stride,
			window: cache.window,
			count,
			channels,
			cold,
			...(tapsPatch === undefined ? {} : { buffer: sectionBuffer }),
		}),
		buildUnitPass(limits, state, {
			base: projected,
			stride,
			rows: 2 * keys,
			width: head,
			epsilon,
			count,
		}),
		buildSigmoidPass(limits, state, {
			count,
			width: values,
			source: { offset: betas, stride, span: values, pitch: 0 },
			destination: { offset: betas, stride },
		}),
		buildDecayPass(
			limits,
			state,
			{
				bias: biasPatch?.offset ?? block.bias - base,
				factor: decayPatch?.offset ?? block.decay - base,
				...(biasPatch === undefined ? {} : { biasBuffer: sectionBuffer }),
				...(decayPatch === undefined ? {} : { factorBuffer: sectionBuffer }),
			},
			{ base: betas + values, stride, width: values, count },
		),
		buildRecurPass(limits, state, {
			rows: projected,
			cells: cache.matrix,
			destination: { offset: outputs.offset, spacing: outputs.stride },
			count,
			keys,
			values,
			width: head,
			stride,
			cold,
		}),
		buildNormalizePass(limits, state, ssmNormPatch?.offset ?? block.norm - base, {
			width: head,
			epsilon,
			count,
			heads: values,
			source: outputs,
			destination: outputs,
			...(ssmNormPatch === undefined ? {} : { buffer: sectionBuffer }),
		}),
		buildCopyPass(limits, state, {
			count,
			width: inner,
			source: { offset: projected + channels, stride },
			destination: { offset: gatedRows, stride: 2 * inner },
		}),
		buildGatePass(limits, state, { source: gatedRows, destination: product, width: inner, count }),
		...buildMultiplyPasses(
			limits,
			state,
			outPatch === undefined
				? { ...block.output, offset: block.output.offset - base }
				: { offset: outPatch.offset, format: 'F32', rows: outPatch.rows },
			{
				columns: inner,
				count,
				source: product,
				destination: { offset: normedRows, stride: dimension },
				...(outPatch === undefined ? {} : { buffer: sectionBuffer }),
			},
		),
		...buildLoraPasses(
			limits,
			state,
			activeAdapter,
			adapterLayout,
			layer,
			[['ssm_out', product, normedRows, dimension]],
			count,
		),
		buildAddPass(limits, state, { base: residual, source: normedRows, length: count * dimension }),
	]
}

/**
 * Builds the passes of one block's feed-forward half, as a forward runs it: the feed-forward
 * normalization, the fused gate and up projection, the SwiGLU gate, the down projection, and the
 * residual sum.
 *
 * @param input - The plan's input
 * @param layer - The block
 * @returns The passes, in dispatch order
 *
 * @example
 * ```ts
 * buildFeedPasses(input, 0)[0]?.program // 'normalize'
 * ```
 */
export function buildFeedPasses(input: PassPlanInput, layer: number): readonly PassDispatch[] {
	const { architecture, weights, limit, limits, count } = input
	const { dimension, width, epsilon } = architecture
	const layout = computeMemoryLayout(architecture, limit)
	const block = weights.blocks[layer]
	if (block === undefined) {
		throw new InferError(`Block ${layer} is no block of the weights.`, {
			code: 'ARGUMENT',
			context: { layer },
		})
	}
	const base = layout.weights
	const state: PassBinding = { buffer: 0, offset: 0, size: base }
	const residual = layout.activations + layout.residual
	const normedRows = layout.activations + layout.normed
	const gatedRows = layout.activations + layout.gated
	const product = layout.activations + layout.product
	const activeAdapter =
		input.adapter !== undefined && input.adapter.scale !== 0 ? input.adapter : undefined
	const adapterLayout =
		activeAdapter === undefined
			? undefined
			: computePassAdapterLayout(activeAdapter, limit, limits.alignment)
	const sectionLayout =
		input.patch === undefined ? undefined : computePassSectionLayout(input.patch, limits.alignment)
	const sectionBuffer = activeAdapter === undefined ? 2 : 3
	const ffnNormPatch =
		sectionLayout?.entries.get(`${layer}:ffn_norm`) ??
		sectionLayout?.entries.get(`${layer}:post_attention_norm`)
	const gatePatch = sectionLayout?.entries.get(`${layer}:ffn_gate`)
	const upPatch = sectionLayout?.entries.get(`${layer}:ffn_up`)
	const downPatch = sectionLayout?.entries.get(`${layer}:ffn_down`)
	return [
		buildNormalizePass(limits, state, ffnNormPatch?.offset ?? block.feedforward - base, {
			width: dimension,
			epsilon,
			count,
			heads: 1,
			source: { offset: residual, stride: dimension, pitch: dimension },
			destination: { offset: normedRows, stride: dimension, pitch: dimension },
			...(ffnNormPatch === undefined ? {} : { buffer: sectionBuffer }),
		}),
		...(gatePatch !== undefined && upPatch !== undefined
			? []
			: block.gate.flatMap((run, index) =>
					buildMultiplyPasses(
						limits,
						state,
						{ ...run, offset: run.offset - base },
						{
							columns: dimension,
							count,
							source: normedRows,
							destination: {
								offset:
									gatedRows +
									block.gate.slice(0, index).reduce((sum, prior) => sum + prior.rows, 0),
								stride: 2 * width,
							},
						},
					),
				)),
		...(gatePatch === undefined
			? []
			: buildMultiplyPasses(
					limits,
					state,
					{ offset: gatePatch.offset, format: 'F32', rows: gatePatch.rows },
					{
						columns: dimension,
						count,
						source: normedRows,
						destination: { offset: gatedRows, stride: 2 * width },
						buffer: sectionBuffer,
					},
				)),
		...(upPatch === undefined
			? []
			: buildMultiplyPasses(
					limits,
					state,
					{ offset: upPatch.offset, format: 'F32', rows: upPatch.rows },
					{
						columns: dimension,
						count,
						source: normedRows,
						destination: { offset: gatedRows + width, stride: 2 * width },
						buffer: sectionBuffer,
					},
				)),
		...buildLoraPasses(
			limits,
			state,
			activeAdapter,
			adapterLayout,
			layer,
			[
				['ffn_gate', normedRows, gatedRows, 2 * width],
				['ffn_up', normedRows, gatedRows + width, 2 * width],
			],
			count,
		),
		buildGatePass(limits, state, { source: gatedRows, destination: product, width, count }),
		...buildMultiplyPasses(
			limits,
			state,
			downPatch === undefined
				? { ...block.down, offset: block.down.offset - base }
				: { offset: downPatch.offset, format: 'F32', rows: downPatch.rows },
			{
				columns: width,
				count,
				source: product,
				destination: { offset: normedRows, stride: dimension },
				...(downPatch === undefined ? {} : { buffer: sectionBuffer }),
			},
		),
		...buildLoraPasses(
			limits,
			state,
			activeAdapter,
			adapterLayout,
			layer,
			[['ffn_down', product, normedRows, dimension]],
			count,
		),
		buildAddPass(limits, state, { base: residual, source: normedRows, length: count * dimension }),
	]
}

/**
 * Plans one graphics forward's passes: its two or three device buffers, the embedding rows, and the
 * first `depth` blocks over `count` rows into cache rows `past` onward.
 *
 * @remarks
 * Buffer 0 holds the state, the kernel memory's bytes before its weights, which every pass binds
 * whole as its first binding; the forward writes each row's token id there, as a 32-bit unsigned
 * integer, from the normed rows' first element. Buffer 1 holds `buildPassWeights`' bytes. When
 * `input.adapter` is present with non-zero `scale`, buffer 2 holds the rank scratch region and
 * aligned LoRA matrices laid out by `computePassAdapterLayout`. The passes run the embedding rows,
 * then each block's mixer, `buildAttentionPasses` or `buildDeltaPasses`, and its `buildFeedPasses`,
 * so the block's output stands in the residual rows, as the CPU's forward leaves it. A readout's
 * passes follow them. `spans` counts the embedding rows' passes, then each block's (including any
 * LoRA dispatches inside that block), so `computePassSubmissions` can group the blocks. Thrown with
 * the `ARGUMENT` code when `count` is no positive integer, `past` no non-negative one, their sum
 * past the limit, or `depth` outside 0 to the blocks; and with the `DEVICE` code when a buffer
 * passes the device's `buffer` limit, a whole-buffer binding passes its `binding` limit, or a
 * pass's binding or workgroups pass theirs.
 *
 * @param input - The shape, the weights, the limit, the device's limits, optional active adapter,
 * and the rows the forward runs
 * @returns The plan
 *
 * @example
 * ```ts
 * const plan = planPasses({ architecture, weights, limit: 128, limits, count: 1, past: 12, depth: 24 })
 * plan.passes[0]?.program // 'embed'
 * ```
 */
export function planPasses(input: PassPlanInput): PassPlan {
	const { architecture, weights, limit, limits, count, past, depth } = input
	if (
		!matchesCount(count, 1) ||
		!matchesCount(past, 0) ||
		past + count > limit ||
		!matchesCount(depth, 0) ||
		depth > weights.blocks.length
	) {
		throw new InferError(
			`A pass plan runs a positive count of rows after a past whose sum with it is at most the limit of ${limit}, through 0 to ${weights.blocks.length} blocks.`,
			{ code: 'ARGUMENT', context: { count, past, limit, depth } },
		)
	}
	const layout = computeMemoryLayout(architecture, limit)
	const attention = weights.blocks.some((block) => block.mixer === 'attention')
	const activeAdapter =
		input.adapter !== undefined && input.adapter.scale !== 0 ? input.adapter : undefined
	const adapterLayout =
		activeAdapter === undefined
			? undefined
			: computePassAdapterLayout(activeAdapter, limit, limits.alignment)
	const sectionLayout =
		input.patch === undefined ? undefined : computePassSectionLayout(input.patch, limits.alignment)
	const sectionBuffer = activeAdapter === undefined ? 2 : 3
	const buffers = [
		layout.weights,
		computePassTable(input) + (attention ? 4 * limit * architecture.rotary : 0),
		...(adapterLayout === undefined ? [] : [adapterLayout.length]),
		...(sectionLayout === undefined ? [] : [sectionLayout.length]),
	]
	const widestBinding = Math.max(layout.weights, adapterLayout?.length ?? 0)
	if (buffers.some((bytes) => bytes > limits.buffer) || widestBinding > limits.binding) {
		throw new InferError(
			`A pass plan needs buffers of ${buffers.join(' and ')} bytes and a binding of ${widestBinding}; the device admits ${limits.buffer} and ${limits.binding}.`,
			{ code: 'DEVICE', context: { buffers, buffer: limits.buffer, binding: limits.binding } },
		)
	}
	const state: PassBinding = { buffer: 0, offset: 0, size: layout.weights }
	const embPatch = sectionLayout?.entries.get('top:token_embd')
	const embedding = buildEmbedPasses(
		limits,
		state,
		embPatch === undefined
			? { ...weights.embedding, offset: weights.embedding.offset - layout.weights }
			: { offset: embPatch.offset, format: 'F32', rows: embPatch.rows },
		{
			columns: architecture.dimension,
			ids: layout.activations + layout.normed,
			destination: layout.activations + layout.residual,
			count,
			...(embPatch === undefined ? {} : { buffer: sectionBuffer }),
		},
	)
	const blocks = weights.blocks
		.slice(0, depth)
		.map((block, layer) => [
			...(block.mixer === 'attention'
				? buildAttentionPasses(input, layer)
				: buildDeltaPasses(input, layer)),
			...buildFeedPasses(input, layer),
		])
	return {
		buffers,
		passes: [...embedding, ...blocks.flat()],
		spans: [embedding.length, ...blocks.map((passes) => passes.length)],
	}
}

/**
 * Computes the passes a forward runs rows `from` to before `to` in: runs of at most `chunk` rows, in
 * order, each `[start, end)`.
 *
 * @remarks
 * With no `taper`, every pass but the last holds `chunk` rows, and the last holds the rest. With a
 * `taper`, a pass that starts at row `start` holds `max(1, round(chunk × taper / (taper + start)))`
 * rows, or the rest when fewer remain, so passes shorten as the rows before them grow: `chunk` rows
 * at row 0, half of `chunk` at row `taper`. A `taper` applies only beside a `chunk`. With no `chunk`
 * the rows run in one pass, and with `to` equal to `from` they run in none. The CPU half's `chunk`
 * and the graphics half's `chunk` and `taper` split their rows here. The result and its pairs are
 * frozen. Thrown with the `ARGUMENT` code when `from` or `to` is no non-negative integer or `to` is
 * below `from`, and when a `chunk` or a `taper` is given that is no positive integer.
 *
 * @param from - The first row the forward runs
 * @param to - The row after the last one the forward runs
 * @param chunk - The most rows one pass runs; default: every row in one pass
 * @param taper - The row at which a pass holds half of `chunk`; default: every pass holds `chunk`
 * @returns Each pass's first row and the row after its last, in order
 *
 * @example
 * ```ts
 * computeRowPasses(5, 17, 5) // [[5, 10], [10, 15], [15, 17]]
 * computeRowPasses(0, 12, 6, 6) // [[0, 6], [6, 9], [9, 11], [11, 12]]
 * ```
 */
export function computeRowPasses(
	from: number,
	to: number,
	chunk?: number,
	taper?: number,
): ReadonlyArray<readonly [start: number, end: number]> {
	if (!matchesCount(from, 0) || !matchesCount(to, 0) || to < from) {
		throw new InferError(
			`A forward's rows run from a non-negative integer row to one at or after it; ${from} to ${to} do not.`,
			{ code: 'ARGUMENT', context: { from, to } },
		)
	}
	if (chunk !== undefined) checkCount(chunk, 'A forward', 'chunk')
	if (taper !== undefined) checkCount(taper, 'A forward', 'taper')
	if (chunk === undefined || taper === undefined) {
		const size = chunk ?? Math.max(1, to - from)
		return Object.freeze(
			Array.from({ length: Math.ceil((to - from) / size) }, (_, index) =>
				Object.freeze([from + index * size, Math.min(to, from + (index + 1) * size)] as const),
			),
		)
	}
	// Each pass starts where the one before it ends, so the walk reads the pass before it; at most
	// `to - from` passes run, one row each at the least.
	const passes: Array<readonly [start: number, end: number]> = []
	for (const _ of Array.from({ length: to - from })) {
		const start = passes.at(-1)?.[1] ?? from
		if (start >= to) break
		const rows = Math.max(1, Math.round((chunk * taper) / (taper + start)))
		passes.push(Object.freeze([start, Math.min(to, start + rows)] as const))
	}
	return Object.freeze(passes)
}

/**
 * Computes how many passes each submission of one pass of rows holds: `max(1, floor(chunk / count))`
 * blocks a submission, so at most `chunk` row-blocks for a pass of at most `chunk` rows, the
 * embedding rows' passes in the first.
 *
 * @remarks
 * `spans` is a plan's `spans`: the embedding rows' pass count, then each block's. A pass of `count`
 * rows puts `max(1, floor(chunk / count))` consecutive blocks in each submission, so a one-row step
 * keeps every block of a base of up to `chunk` blocks in one submission, and a pass of `chunk` rows
 * submits one block at a time. A pass of more than `chunk` rows, such as a long `embed`, also submits
 * one block at a time, so each of its submissions holds more than `chunk` row-blocks. The counts sum
 * to the passes `spans` counts, and spans with no block take one submission. Thrown with the
 * `ARGUMENT` code when `count` or `chunk` is no positive integer, or when `spans` is empty or holds a
 * count that is no non-negative integer.
 *
 * @param spans - The embedding rows' pass count, then each block's
 * @param count - The number of rows the pass runs
 * @param chunk - The most row-blocks one submission holds for a pass of at most `chunk` rows
 * @returns Each submission's pass count, in order
 *
 * @example
 * ```ts
 * computePassSubmissions([1, 20, 20, 20], 47, 128) // [41, 20]
 * ```
 */
export function computePassSubmissions(
	spans: readonly number[],
	count: number,
	chunk: number,
): readonly number[] {
	checkCount(count, 'A pass grouping', 'count')
	checkCount(chunk, 'A pass grouping', 'chunk')
	const [embedding, ...blocks] = spans
	if (embedding === undefined || !spans.every((span) => matchesCount(span, 0))) {
		throw new InferError(
			`A pass grouping needs the embedding rows' pass count, then each block's, each a non-negative integer; it was given ${spans.length} counts.`,
			{ code: 'ARGUMENT', context: { spans: [...spans] } },
		)
	}
	const size = Math.max(1, Math.floor(chunk / count))
	return Object.freeze(
		Array.from({ length: Math.max(1, Math.ceil(blocks.length / size)) }, (_, group) =>
			blocks
				.slice(group * size, (group + 1) * size)
				.reduce((sum, span) => sum + span, group === 0 ? embedding : 0),
		),
	)
}

/**
 * Infers a WebGPU adapter's hardware tier (`'discrete'`, `'integrated'`, `'software'`, or
 * `'unknown'`) from its vendor, architecture, fallback flag, and optional description string.
 *
 * @param vendor - Adapter vendor identifier
 * @param architecture - Adapter architecture family
 * @param fallback - True when WebGPU marks the adapter as a fallback adapter
 * @param description - Optional adapter description text
 * @returns Classified hardware tier
 *
 * @example
 * ```ts
 * inferDeviceTier('nvidia', 'turing', false) // 'discrete'
 * inferDeviceTier('google', 'swiftshader', true) // 'software'
 * ```
 */
export function inferDeviceTier(
	vendor: string,
	architecture: string,
	fallback: boolean,
	description = '',
): DeviceTier {
	if (fallback) return 'software'
	const text = `${vendor} ${architecture} ${description}`.toLowerCase()
	if (
		/\b(swiftshader|llvmpipe|lavapipe|warp|software|cpu)\b/.test(text) ||
		text.includes('microsoft basic render')
	) {
		return 'software'
	}
	if (
		/\b(nvidia|geforce|rtx|gtx|quadro|tesla|turing|ampere|ada|hopper|blackwell|pascal|maxwell|rdna|navi|polaris|alchemist|battlemage|arc)\b/.test(
			text,
		) ||
		text.includes('radeon rx') ||
		text.includes('radeon pro')
	) {
		return 'discrete'
	}
	if (
		/\b(apple|intel|uhd|iris|adreno|mali|immortalis|powervr|qualcomm|arm|integrated)\b/.test(
			text,
		) ||
		/\b(gen-?\d+|xe|m[1-9])\b/.test(text) ||
		text.includes('radeon graphics')
	) {
		return 'integrated'
	}
	return 'unknown'
}

/**
 * Judges whether a graphics run fits a page's device, returning every reason to refuse it in
 * `DEVICE_REFUSALS` order together with the adapter's vendor, architecture, hardware tier, and
 * optional shader feature availability.
 *
 * @remarks
 * A page with no reading is refused as `absent` alone. A run whose largest buffer or binding equals
 * the reading's limit is admitted. The result and its list are frozen. Thrown with the `ARGUMENT`
 * code when `buffer` or `binding` is not a non-negative safe integer, naming each such member.
 *
 * @param input - The reading, and the most bytes one buffer and one binding of the run hold
 * @returns The refusals and adapter diagnostics; an empty refusal list admits the run
 *
 * @example
 * ```ts
 * chooseDevice({ buffer: 64, binding: 64 }).refusals // ['absent']
 * ```
 */
export function chooseDevice(input: DeviceChoiceInput): DeviceChoiceResult {
	const { reading, buffer, binding } = input
	checkFaults(
		[
			[
				{ buffer },
				matchesCount(buffer, 0),
				`its buffer is ${renderNumber(buffer)}, not a non-negative safe integer`,
			],
			[
				{ binding },
				matchesCount(binding, 0),
				`its binding is ${renderNumber(binding)}, not a non-negative safe integer`,
			],
		],
		(named) => `A device choice refuses its input: ${named}.`,
	)
	const found: Readonly<Record<DeviceRefusal, boolean>> = {
		absent: reading === undefined,
		fallback: reading !== undefined && reading.fallback,
		buffer: reading !== undefined && buffer > reading.limits.buffer,
		binding: reading !== undefined && binding > reading.limits.binding,
	}
	return Object.freeze({
		refusals: Object.freeze(DEVICE_REFUSALS.filter((refusal) => found[refusal])),
		vendor: reading?.vendor ?? '',
		architecture: reading?.architecture ?? '',
		tier: reading?.tier ?? 'unknown',
		subgroups: reading?.subgroups ?? false,
		f16: reading?.f16 ?? false,
	})
}

/**
 * Refuses malformed LoRA adapter configuration options with the `ARGUMENT` code.
 *
 * @remarks
 * Verifies that `digest` is a 64-character lowercase SHA-256 hex string, `family` names an
 * `ARCHITECTURE_FAMILIES` key, `alpha` is a positive finite number, optional `base` is a SHA-256
 * hex string, optional `scale` is finite, and `pairs` is a non-empty list of valid `AdapterPair`
 * records with distinct names and `(layer, target)` slots.
 *
 * @param options - The adapter options to check
 *
 * @example
 * ```ts
 * checkAdapterOptions({ digest: 'a'.repeat(64), family: 'llama', alpha: 4, pairs })
 * ```
 */
export function checkAdapterOptions(options: AdapterOptions): void {
	if (!isString(options.digest) || !SHA256_PATTERN.test(options.digest)) {
		throw new InferError(
			`An adapter needs a 64-character lowercase SHA-256 digest; it received ${quoteFaultText(String(options.digest))}.`,
			{ code: 'ARGUMENT', context: { digest: options.digest } },
		)
	}
	if (!keyOf(ARCHITECTURE_FAMILIES)(options.family)) {
		throw new InferError(
			`An adapter targets a declared decoder family; ${quoteFaultText(String(options.family))} is not one.`,
			{ code: 'ARGUMENT', context: { family: options.family } },
		)
	}
	if (!isPositiveNumber(options.alpha)) {
		throw new InferError(
			`An adapter needs a positive finite alpha; it received ${renderNumber(options.alpha)}.`,
			{ code: 'ARGUMENT', context: { alpha: options.alpha } },
		)
	}
	if (
		options.base !== undefined &&
		(!isString(options.base) || !SHA256_PATTERN.test(options.base))
	) {
		throw new InferError(
			`An adapter base binding needs a 64-character lowercase SHA-256 digest; it received ${quoteFaultText(String(options.base))}.`,
			{ code: 'ARGUMENT', context: { base: options.base } },
		)
	}
	if (options.scale !== undefined && !isFiniteNumber(options.scale)) {
		throw new InferError(
			`An adapter needs a finite scale; it received ${renderNumber(options.scale)}.`,
			{ code: 'ARGUMENT', context: { scale: options.scale } },
		)
	}
	if (!isArray(options.pairs) || options.pairs.length === 0) {
		throw new InferError('An adapter needs at least one low-rank LoRA pair.', {
			code: 'ARGUMENT',
			context: { pairs: isArray(options.pairs) ? options.pairs.length : 0 },
		})
	}
	const seen = new Set<string>()
	const names = new Set<string>()
	for (const pair of options.pairs) {
		if (!isAdapterPair(pair)) {
			throw new InferError('An adapter pair failed shape, target, or finite-weight validation.', {
				code: 'ARGUMENT',
			})
		}
		const slot = `${pair.layer}:${pair.target}`
		if (seen.has(slot) || names.has(pair.name)) {
			throw new InferError(
				`An adapter holds duplicate pairs for ${quoteFaultText(pair.name)} at layer ${pair.layer}.`,
				{ code: 'ARGUMENT', context: { name: pair.name, layer: pair.layer, target: pair.target } },
			)
		}
		seen.add(slot)
		names.add(pair.name)
	}
}

/**
 * Verifies that a LoRA adapter fits a decoder architecture and optional base file digest, refusing
 * any mismatch with the `BINDING` code.
 *
 * @remarks
 * Refuses a mismatched architecture family, a defined `adapter.base` that disagrees with `digest`,
 * any pair whose layer index is out of range for `architecture.layers`, any pair whose group
 * disagrees with that layer's mixer (`attention` versus `delta`), and any pair whose `[columns,
 * rows]` shape disagrees with `computeTensorDimensions` for `${pair.target}.weight`.
 *
 * @param adapter - The adapter to check
 * @param architecture - The target decoder architecture
 * @param digest - Optional base file SHA-256 digest to match against `adapter.base`
 *
 * @example
 * ```ts
 * checkAdapterBinding(adapter, backbone.architecture, backbone.digest)
 * ```
 */
export function checkAdapterBinding(
	adapter: AdapterInterface,
	architecture: Architecture,
	digest?: Digest,
): void {
	if (adapter.family !== architecture.family) {
		throw new InferError(
			`The adapter targets family ${quoteFaultText(adapter.family)}; the backbone is ${quoteFaultText(architecture.family)}.`,
			{ code: 'BINDING', context: { family: adapter.family, architecture: architecture.family } },
		)
	}
	if (adapter.base !== undefined && digest !== undefined && adapter.base !== digest) {
		throw new InferError(
			`The adapter binds to base ${quoteFaultText(adapter.base)}; the backbone is ${quoteFaultText(digest)}.`,
			{ code: 'BINDING', context: { base: adapter.base, digest } },
		)
	}
	const mixers = computeMixers(architecture)
	for (const pair of adapter.pairs) {
		if (!Number.isInteger(pair.layer) || pair.layer < 0 || pair.layer >= architecture.layers) {
			throw new InferError(
				`The adapter pair ${quoteFaultText(pair.name)} targets layer ${pair.layer}; the backbone holds ${architecture.layers} layers.`,
				{
					code: 'BINDING',
					context: { name: pair.name, layer: pair.layer, layers: architecture.layers },
				},
			)
		}
		const mixer = mixers[pair.layer]
		if (
			(pair.group === 'attention' && mixer !== 'attention') ||
			(pair.group === 'delta' && mixer !== 'delta')
		) {
			throw new InferError(
				`The adapter pair ${quoteFaultText(pair.name)} targets a ${pair.group} block at layer ${pair.layer}; that layer is a ${mixer ?? 'unknown'} block.`,
				{
					code: 'BINDING',
					context: { name: pair.name, layer: pair.layer, group: pair.group, mixer },
				},
			)
		}
		const expected = computeTensorDimensions(`${pair.target}.weight`, architecture)
		if (expected.length !== 2 || expected[0] !== pair.columns || expected[1] !== pair.rows) {
			throw new InferError(
				`The adapter pair ${quoteFaultText(pair.name)} has shape [${pair.columns}, ${pair.rows}]; the backbone expects [${expected.join(', ')}].`,
				{
					code: 'BINDING',
					context: { name: pair.name, dimensions: [pair.columns, pair.rows], expected },
				},
			)
		}
	}
}

/**
 * Reads a GGUF LoRA adapter file through a byte source and returns validated `AdapterOptions`
 * widened to single precision.
 *
 * @remarks
 * Verifies `general.type === 'adapter'`, `adapter.type === 'lora'`, a declared
 * `general.architecture` family, a positive finite `adapter.lora.alpha`, an optional SHA-256
 * `orkestrel.base` digest, at least one complete `.lora_a` / `.lora_b` pair whose format is in
 * `ADAPTER_FORMATS` (`F32`, `F16`, or `BF16`), exact 2D tensor extents with matching low-rank inner
 * dimension, and finite widened weights. Refuses any violation with the `FORMAT` code, and respects
 * `signal` with the `ABORT` code.
 *
 * @param source - The adapter GGUF byte source
 * @param signal - Optional abort signal
 * @returns The parsed adapter configuration ready for `new Adapter(...)`
 *
 * @example
 * ```ts
 * const options = await readAdapter(new MemorySource(bytes))
 * options.family // 'llama'
 * ```
 */
export async function readAdapter(
	source: ByteSourceInterface,
	signal?: AbortSignal,
): Promise<AdapterOptions> {
	const [bytes, digest, header] = await readGGUFFile(source, 'The adapter load', signal)
	const role = requireMetadata(
		readMetadataString(header.metadata, ADAPTER_KEYS.role),
		ADAPTER_KEYS.role,
	)
	if (role !== 'adapter') {
		throw new InferError(
			`The file declares ${ADAPTER_KEYS.role} as ${quoteFaultText(role)}; an adapter file declares "adapter".`,
			{ code: 'FORMAT', context: { key: ADAPTER_KEYS.role, role } },
		)
	}
	const format = requireMetadata(
		readMetadataString(header.metadata, ADAPTER_KEYS.format),
		ADAPTER_KEYS.format,
	)
	if (format !== 'lora') {
		throw new InferError(
			`The adapter declares ${ADAPTER_KEYS.format} as ${quoteFaultText(format)}; the runtime reads "lora".`,
			{ code: 'FORMAT', context: { key: ADAPTER_KEYS.format, format } },
		)
	}
	const family = readFamily(header.metadata)
	const alpha = requireMetadata(
		readMetadataNumber(header.metadata, ADAPTER_KEYS.alpha),
		ADAPTER_KEYS.alpha,
	)
	if (!isPositiveNumber(alpha)) {
		throw new InferError(
			`The adapter declares ${ADAPTER_KEYS.alpha} as ${renderNumber(alpha)}; it must be a positive finite number.`,
			{ code: 'FORMAT', context: { key: ADAPTER_KEYS.alpha, alpha } },
		)
	}
	const base = readMetadataString(header.metadata, ADAPTER_KEYS.base)
	if (base !== undefined && !SHA256_PATTERN.test(base)) {
		throw new InferError(
			`The adapter declares ${ADAPTER_KEYS.base} as ${quoteFaultText(base)}; it must be a 64-character lowercase SHA-256 digest.`,
			{ code: 'FORMAT', context: { key: ADAPTER_KEYS.base, base } },
		)
	}
	if (header.tensors.length === 0) {
		throw new InferError('The adapter file holds no LoRA tensors.', {
			code: 'FORMAT',
			context: { tensors: 0 },
		})
	}
	const grouped = new Map<
		string,
		{ readonly layer: number; readonly target: AdapterTarget; a?: GGUFTensor; b?: GGUFTensor }
	>()
	for (const tensor of header.tensors) {
		if (!ADAPTER_FORMATS.some((admitted) => admitted === tensor.format)) {
			throw new InferError(
				`The adapter tensor ${quoteFaultText(tensor.name)} is stored as ${quoteFaultText(tensor.format)}; the runtime reads ${ADAPTER_FORMATS.join(', ')}.`,
				{ code: 'FORMAT', context: { name: tensor.name, format: tensor.format } },
			)
		}
		const match = ADAPTER_TENSOR_PATTERN.exec(tensor.name)
		const rawLayer = match?.[1]
		const rawTarget = match?.[2]
		const side = match?.[3]
		if (
			match === null ||
			rawLayer === undefined ||
			(rawLayer.length > 1 && rawLayer.startsWith('0')) ||
			!isAdapterTarget(rawTarget) ||
			(side !== 'lora_a' && side !== 'lora_b')
		) {
			throw new InferError(
				`The adapter tensor ${quoteFaultText(tensor.name)} does not name a supported LoRA target pair.`,
				{ code: 'FORMAT', context: { name: tensor.name } },
			)
		}
		const layer = Number(rawLayer)
		if (!Number.isSafeInteger(layer)) {
			throw new InferError(
				`The adapter tensor ${quoteFaultText(tensor.name)} names an out-of-range layer index.`,
				{ code: 'FORMAT', context: { name: tensor.name, layer: rawLayer } },
			)
		}
		if (
			tensor.dimensions.length !== 2 ||
			!isPositiveInteger(tensor.dimensions[0]) ||
			!isPositiveInteger(tensor.dimensions[1])
		) {
			throw new InferError(
				`The adapter tensor ${quoteFaultText(tensor.name)} has extents [${tensor.dimensions.join(', ')}]; LoRA tensors are 2D with positive extents.`,
				{ code: 'FORMAT', context: { name: tensor.name, dimensions: tensor.dimensions } },
			)
		}
		const start = header.offset + tensor.offset
		const byteLength = computeTensorBytes(tensor)
		if (start + byteLength > bytes.length) {
			throw new InferError(
				`The adapter tensor ${quoteFaultText(tensor.name)} extends past the end of the file.`,
				{ code: 'FORMAT', context: { name: tensor.name, start, byteLength, bytes: bytes.length } },
			)
		}
		const name = `blk.${layer}.${rawTarget}.weight`
		const entry = grouped.get(name) ?? { layer, target: rawTarget }
		if (
			(side === 'lora_a' && entry.a !== undefined) ||
			(side === 'lora_b' && entry.b !== undefined)
		) {
			throw new InferError(
				`The adapter file holds a duplicate ${side} tensor for ${quoteFaultText(name)}.`,
				{ code: 'FORMAT', context: { name, side } },
			)
		}
		if (side === 'lora_a') entry.a = tensor
		else entry.b = tensor
		grouped.set(name, entry)
	}
	const ordered = [...grouped.entries()].sort(
		([, left], [, right]) =>
			left.layer - right.layer ||
			ADAPTER_TARGETS.indexOf(left.target) - ADAPTER_TARGETS.indexOf(right.target),
	)
	const pairs: AdapterPair[] = []
	for (const [name, entry] of ordered) {
		if (entry.a === undefined || entry.b === undefined) {
			throw new InferError(
				`The adapter pair ${quoteFaultText(name)} is incomplete; every LoRA target needs both lora_a and lora_b.`,
				{ code: 'FORMAT', context: { name } },
			)
		}
		const [columns, rankA] = entry.a.dimensions
		const [rankB, rows] = entry.b.dimensions
		if (
			columns === undefined ||
			rankA === undefined ||
			rankB === undefined ||
			rows === undefined ||
			rankA !== rankB
		) {
			throw new InferError(
				`The adapter pair ${quoteFaultText(name)} has mismatched LoRA ranks: lora_a rank ${String(rankA)} versus lora_b rank ${String(rankB)}.`,
				{ code: 'FORMAT', context: { name, rankA, rankB } },
			)
		}
		const startA = header.offset + entry.a.offset
		const down = widenTensor(
			bytes.subarray(startA, startA + computeTensorBytes(entry.a)),
			entry.a.format,
		)
		const startB = header.offset + entry.b.offset
		const up = widenTensor(
			bytes.subarray(startB, startB + computeTensorBytes(entry.b)),
			entry.b.format,
		)
		if (!down.every(Number.isFinite) || !up.every(Number.isFinite)) {
			throw new InferError(
				`The adapter pair ${quoteFaultText(name)} holds a non-finite weight value.`,
				{ code: 'FORMAT', context: { name } },
			)
		}
		const spec = ADAPTER_TARGET_SPECS[entry.target]
		pairs.push(
			Object.freeze({
				name,
				layer: entry.layer,
				group: spec.group,
				slot: spec.slot,
				target: entry.target,
				columns,
				rows,
				rank: rankA,
				alpha,
				down,
				up,
			}),
		)
	}
	return {
		digest,
		family,
		alpha,
		...(base === undefined ? {} : { base }),
		pairs: Object.freeze(pairs),
	}
}

/**
 * Adds one LoRA adapter pair's low-rank update `scale * (alpha / rank) * ((x * A^T) * B^T)` into
 * an output activation slice in place without mutating base weights.
 *
 * @remarks
 * Under `strict`, intermediate dot products and the final addition accumulate in `Float64` with
 * `Math.fround` stores so results stay bit-identical across hosts; under `fast` (`strict === false`),
 * intermediate products accumulate in single precision. A zero effective factor (`scale === 0`) or
 * zero row count returns immediately without touching `view`. Throws with the `ARGUMENT` code when
 * `scale` is non-finite.
 *
 * @param view - The activation buffer view holding input rows and destination output slices
 * @param pair - The LoRA pair to apply
 * @param input - Float32 element offset of the first input row (stride `pair.columns`)
 * @param output - Float32 element offset of the first output slice
 * @param stride - Float32 element stride between consecutive output rows
 * @param count - Number of token rows to update
 * @param scale - Finite adapter scale multiplier
 * @param strict - If `true`, accumulate in `Float64`; otherwise accumulate in `Float32`
 *
 * @example
 * ```ts
 * applyAdapterPair(view, pair, 0, 4, 4, 1, 1, true)
 * ```
 */
export function applyAdapterPair(
	view: Float32Array,
	pair: AdapterPair,
	input: number,
	output: number,
	stride: number,
	count: number,
	scale: number,
	strict: boolean,
): void {
	if (!isFiniteNumber(scale)) {
		throw new InferError(
			`Applying an adapter pair needs a finite scale; it received ${renderNumber(scale)}.`,
			{ code: 'ARGUMENT', context: { scale } },
		)
	}
	const factor = scale * (pair.alpha / pair.rank)
	if (factor === 0 || count === 0) return
	const { columns, rows, rank, down, up } = pair
	if (strict) {
		const hidden = new Float64Array(rank)
		for (let row = 0; row < count; row += 1) {
			const source = input + row * columns
			const destination = output + row * stride
			for (let index = 0; index < rank; index += 1) {
				const base = index * columns
				let sum = 0
				for (let column = 0; column < columns; column += 1) {
					sum += (view[source + column] ?? 0) * (down[base + column] ?? 0)
				}
				hidden[index] = sum
			}
			for (let out = 0; out < rows; out += 1) {
				const base = out * rank
				let sum = 0
				for (let index = 0; index < rank; index += 1) {
					sum += (up[base + index] ?? 0) * (hidden[index] ?? 0)
				}
				view[destination + out] = Math.fround((view[destination + out] ?? 0) + factor * sum)
			}
		}
		return
	}
	const hidden = new Float32Array(rank)
	const factor32 = Math.fround(factor)
	for (let row = 0; row < count; row += 1) {
		const source = input + row * columns
		const destination = output + row * stride
		for (let index = 0; index < rank; index += 1) {
			const base = index * columns
			let sum = 0
			for (let column = 0; column < columns; column += 1) {
				sum = Math.fround(
					sum + Math.fround((view[source + column] ?? 0) * (down[base + column] ?? 0)),
				)
			}
			hidden[index] = sum
		}
		for (let out = 0; out < rows; out += 1) {
			const base = out * rank
			let sum = 0
			for (let index = 0; index < rank; index += 1) {
				sum = Math.fround(sum + Math.fround((up[base + index] ?? 0) * (hidden[index] ?? 0)))
			}
			view[destination + out] = Math.fround(
				(view[destination + out] ?? 0) + Math.fround(factor32 * sum),
			)
		}
	}
}

/**
 * Applies every LoRA pair of `adapter` matching a decoder layer and a list of projection slices.
 *
 * @remarks
 * Returns immediately with no memory writes when `adapter` is undefined, `adapter.scale === 0`, or
 * `count === 0`.
 *
 * @param view - The activation buffer view
 * @param adapter - Optional active adapter
 * @param layer - Zero-based decoder block index
 * @param slices - Target stems paired with their `(input, output, stride)` element offsets
 * @param count - Number of token rows to update
 * @param strict - If `true`, accumulate in `Float64`; otherwise in `Float32`
 *
 * @example
 * ```ts
 * applyLayerAdapters(view, adapter, 0, [['ffn_gate', 0, 4, 8]], 1, true)
 * ```
 */
export function applyLayerAdapters(
	view: Float32Array,
	adapter: AdapterInterface | undefined,
	layer: number,
	slices: ReadonlyArray<
		readonly [target: AdapterTarget, input: number, output: number, stride: number]
	>,
	count: number,
	strict: boolean,
): void {
	if (adapter === undefined || adapter.scale === 0 || count === 0) return
	for (const [target, input, output, stride] of slices) {
		const pair = adapter.pairs.find(
			(candidate) => candidate.layer === layer && candidate.target === target,
		)
		if (pair !== undefined) {
			applyAdapterPair(view, pair, input, output, stride, count, adapter.scale, strict)
		}
	}
}

/**
 * Validates `SectionOptions` passed to `new Section(...)`, refusing malformed digests, families,
 * duplicate entries, invalid shapes, or non-finite values with the `ARGUMENT` code.
 *
 * @param options - The section patch configuration to validate
 *
 * @example
 * ```ts
 * checkSectionOptions({ digest, family: 'llama', entries })
 * ```
 */
export function checkSectionOptions(options: SectionOptions): void {
	if (!isString(options.digest) || !SHA256_PATTERN.test(options.digest)) {
		throw new InferError(
			`A section patch needs a 64-character lowercase SHA-256 digest; it received ${quoteFaultText(String(options.digest))}.`,
			{ code: 'ARGUMENT', context: { digest: options.digest } },
		)
	}
	if (!keyOf(ARCHITECTURE_FAMILIES)(options.family)) {
		throw new InferError(
			`A section patch needs a declared decoder family; ${quoteFaultText(String(options.family))} is not one.`,
			{ code: 'ARGUMENT', context: { family: options.family } },
		)
	}
	if (
		options.base !== undefined &&
		(!isString(options.base) || !SHA256_PATTERN.test(options.base))
	) {
		throw new InferError(
			`A section patch's base digest must be a 64-character lowercase SHA-256 digest; it received ${quoteFaultText(String(options.base))}.`,
			{ code: 'ARGUMENT', context: { base: options.base } },
		)
	}
	if (!isArray(options.entries) || options.entries.length === 0) {
		throw new InferError('A section patch needs at least one full-rank replacement entry.', {
			code: 'ARGUMENT',
			context: {
				entries: isArray(options.entries) ? options.entries.length : typeof options.entries,
			},
		})
	}
	const keys = new Set<string>()
	const names = new Set<string>()
	for (const entry of options.entries) {
		if (!isSectionEntry(entry)) {
			throw new InferError(
				`The section entry ${quoteFaultText(String(isRecord(entry) ? entry['name'] : entry))} is invalid.`,
				{ code: 'ARGUMENT', context: { entry: isRecord(entry) ? entry['name'] : typeof entry } },
			)
		}
		const key = `${entry.layer ?? 'top'}:${entry.target}`
		if (keys.has(key) || names.has(entry.name)) {
			throw new InferError(
				`A section patch holds duplicate replacement entries for ${quoteFaultText(entry.name)}.`,
				{ code: 'ARGUMENT', context: { name: entry.name } },
			)
		}
		keys.add(key)
		names.add(entry.name)
	}
}

/**
 * Verifies that a full-rank `Section` patch fits a backbone's family, optional base digest, block
 * count, block mixers, and per-tensor dimensions, refusing mismatches with the `BINDING` code.
 *
 * @param patch - The section patch to check
 * @param architecture - The target backbone's architecture
 * @param base - The target backbone's SHA-256 base digest
 *
 * @example
 * ```ts
 * checkSectionBinding(patch, backbone.architecture, backbone.digest)
 * ```
 */
export function checkSectionBinding(
	patch: SectionInterface,
	architecture: Architecture,
	base?: Digest,
): void {
	if (patch.family !== architecture.family) {
		throw new InferError(
			`The section patch targets family ${quoteFaultText(patch.family)}, which does not match backbone family ${quoteFaultText(architecture.family)}.`,
			{ code: 'BINDING', context: { patch: patch.family, backbone: architecture.family } },
		)
	}
	if (patch.base !== undefined && base !== undefined && patch.base !== base) {
		throw new InferError(
			`The section patch binds to base ${patch.base}, which does not match backbone digest ${base}.`,
			{ code: 'BINDING', context: { patch: patch.base, backbone: base } },
		)
	}
	const mixers = computeMixers(architecture)
	const tables = BLOCK_TENSORS[architecture.family]
	for (const entry of patch.entries) {
		const suffix = SECTION_TARGET_SUFFIXES[entry.target]
		if (entry.layer !== undefined) {
			const mixer = mixers[entry.layer]
			if (mixer === undefined) {
				throw new InferError(
					`The section entry ${quoteFaultText(entry.name)} targets layer ${entry.layer}, outside the backbone's ${architecture.layers} layers.`,
					{
						code: 'BINDING',
						context: { name: entry.name, layer: entry.layer, layers: architecture.layers },
					},
				)
			}
			if (!Object.hasOwn(tables[mixer], suffix)) {
				throw new InferError(
					`The section entry ${quoteFaultText(entry.name)} does not match ${mixer} block ${entry.layer} of family ${quoteFaultText(architecture.family)}.`,
					{
						code: 'BINDING',
						context: { name: entry.name, layer: entry.layer, mixer, family: architecture.family },
					},
				)
			}
		}
		const expected = computeTensorDimensions(suffix, architecture)
		const columns = expected[0] ?? 1
		const rows = expected[1] ?? 1
		if (entry.columns !== columns || entry.rows !== rows) {
			throw new InferError(
				`The section entry ${quoteFaultText(entry.name)} has shape [${entry.rows}, ${entry.columns}]; the backbone expects [${rows}, ${columns}].`,
				{
					code: 'BINDING',
					context: {
						name: entry.name,
						rows: entry.rows,
						columns: entry.columns,
						expectedRows: rows,
						expectedColumns: columns,
					},
				},
			)
		}
	}
}

/**
 * Reads a GGUF full-rank section patch file through a byte source and returns validated
 * `SectionOptions` widened to single precision.
 *
 * @remarks
 * Verifies `general.type === 'patch'`, `orkestrel.patch.version === 1`, a declared
 * `general.architecture` family, an optional SHA-256 `orkestrel.base` digest, at least one valid
 * replacement tensor whose format is in `SECTION_FORMATS` (`F32`, `BF16`, or `Q8_0`), positive 1D
 * or 2D extents, no duplicates, and finite widened values. Refuses any violation with the `FORMAT`
 * code, and respects `signal` with the `ABORT` code.
 *
 * @param source - The section patch GGUF byte source
 * @param signal - Optional abort signal
 * @returns The parsed section configuration ready for `new Section(...)`
 *
 * @example
 * ```ts
 * const options = await readSection(new MemorySource(bytes))
 * options.entries.length > 0 // true
 * ```
 */
export async function readSection(
	source: ByteSourceInterface,
	signal?: AbortSignal,
): Promise<SectionOptions> {
	const [bytes, digest, header] = await readGGUFFile(source, 'The section patch load', signal)
	const role = requireMetadata(
		readMetadataString(header.metadata, SECTION_KEYS.role),
		SECTION_KEYS.role,
	)
	if (role !== 'patch') {
		throw new InferError(
			`The file declares ${SECTION_KEYS.role} as ${quoteFaultText(role)}; a section patch declares "patch".`,
			{ code: 'FORMAT', context: { key: SECTION_KEYS.role, role } },
		)
	}
	const version = requireMetadata(
		readMetadataInteger(header.metadata, SECTION_KEYS.version),
		SECTION_KEYS.version,
	)
	if (version !== 1) {
		throw new InferError(
			`The section patch declares ${SECTION_KEYS.version} as ${version}; the runtime reads version 1.`,
			{ code: 'FORMAT', context: { key: SECTION_KEYS.version, version } },
		)
	}
	const family = readFamily(header.metadata)
	const base = readMetadataString(header.metadata, SECTION_KEYS.base)
	if (base !== undefined && !SHA256_PATTERN.test(base)) {
		throw new InferError(
			`The section patch declares ${SECTION_KEYS.base} as ${quoteFaultText(base)}; it must be a 64-character lowercase SHA-256 digest.`,
			{ code: 'FORMAT', context: { key: SECTION_KEYS.base, base } },
		)
	}
	if (header.tensors.length === 0) {
		throw new InferError('The section patch file holds no replacement tensors.', {
			code: 'FORMAT',
			context: { tensors: 0 },
		})
	}
	const suffixToTarget = new Map<string, SectionTarget>(
		SECTION_TARGETS.map((target) => [SECTION_TARGET_SUFFIXES[target], target]),
	)
	const seen = new Set<string>()
	const entries: SectionEntry[] = []
	for (const tensor of header.tensors) {
		if (!SECTION_FORMATS.some((admitted) => admitted === tensor.format)) {
			throw new InferError(
				`The section tensor ${quoteFaultText(tensor.name)} is stored as ${quoteFaultText(tensor.format)}; the runtime reads ${SECTION_FORMATS.join(', ')}.`,
				{ code: 'FORMAT', context: { name: tensor.name, format: tensor.format } },
			)
		}
		const match = SECTION_TENSOR_PATTERN.exec(tensor.name)
		const rawLayer = match?.[1]
		const rawSuffix = match?.[2]
		const rawTop = match?.[3]
		const target =
			rawTop !== undefined
				? isSectionTarget(rawTop)
					? rawTop
					: undefined
				: rawSuffix === undefined
					? undefined
					: suffixToTarget.get(rawSuffix)
		if (
			match === null ||
			target === undefined ||
			(rawLayer !== undefined && rawLayer.length > 1 && rawLayer.startsWith('0'))
		) {
			throw new InferError(
				`The section tensor ${quoteFaultText(tensor.name)} does not name a supported replacement target.`,
				{ code: 'FORMAT', context: { name: tensor.name } },
			)
		}
		const layer = rawLayer === undefined ? undefined : Number(rawLayer)
		if (layer !== undefined && !Number.isSafeInteger(layer)) {
			throw new InferError(
				`The section tensor ${quoteFaultText(tensor.name)} names an out-of-range layer index.`,
				{ code: 'FORMAT', context: { name: tensor.name, layer: rawLayer } },
			)
		}
		if (
			(tensor.dimensions.length !== 1 && tensor.dimensions.length !== 2) ||
			!isPositiveInteger(tensor.dimensions[0]) ||
			(tensor.dimensions.length === 2 && !isPositiveInteger(tensor.dimensions[1]))
		) {
			throw new InferError(
				`The section tensor ${quoteFaultText(tensor.name)} has extents [${tensor.dimensions.join(', ')}]; replacement tensors are 1D or 2D with positive extents.`,
				{ code: 'FORMAT', context: { name: tensor.name, dimensions: tensor.dimensions } },
			)
		}
		const key = `${layer ?? 'top'}:${target}`
		if (seen.has(key)) {
			throw new InferError(
				`The section patch holds duplicate tensors for ${quoteFaultText(tensor.name)}.`,
				{ code: 'FORMAT', context: { name: tensor.name } },
			)
		}
		seen.add(key)
		const start = header.offset + tensor.offset
		const byteLength = computeTensorBytes(tensor)
		if (start + byteLength > bytes.length) {
			throw new InferError(
				`The section tensor ${quoteFaultText(tensor.name)} extends past the end of the file.`,
				{ code: 'FORMAT', context: { name: tensor.name, start, byteLength, bytes: bytes.length } },
			)
		}
		const values = widenTensor(bytes.subarray(start, start + byteLength), tensor.format)
		if (!values.every(Number.isFinite)) {
			throw new InferError(
				`The section tensor ${quoteFaultText(tensor.name)} holds a non-finite weight value.`,
				{ code: 'FORMAT', context: { name: tensor.name } },
			)
		}
		const columns = tensor.dimensions[0] ?? 1
		const rows = tensor.dimensions[1] ?? 1
		entries.push(
			Object.freeze({
				name: tensor.name,
				...(layer === undefined ? {} : { layer }),
				target,
				rows,
				columns,
				values,
			}),
		)
	}
	entries.sort(
		(left, right) =>
			(left.layer ?? Number.MAX_SAFE_INTEGER) - (right.layer ?? Number.MAX_SAFE_INTEGER) ||
			SECTION_TARGETS.indexOf(left.target) - SECTION_TARGETS.indexOf(right.target),
	)
	return {
		digest,
		family,
		...(base === undefined ? {} : { base }),
		entries: Object.freeze(entries),
	}
}

/**
 * Multiplies `count` activation rows by an `F32` full-rank replacement matrix slice (`Y = X * W^T`),
 * writing `rowCount` output values per row into `view` without mutating base kernel weights.
 *
 * @param view - The activation buffer view holding input rows and destination output rows
 * @param values - Row-major `[totalRows, columns]` `F32` replacement weights
 * @param rowStart - First matrix row to evaluate (default `0`)
 * @param rowCount - Number of matrix rows to evaluate
 * @param columns - Number of input columns per row
 * @param input - Float32 element offset of the first input row (stride `columns`)
 * @param output - Float32 element offset of the first output row
 * @param stride - Float32 element stride between consecutive output rows
 * @param count - Number of activation rows
 * @param strict - If `true`, accumulate in `Float64`; otherwise in `Float32`
 *
 * @example
 * ```ts
 * applySectionMatrix(view, weights, 0, 4, 8, 0, 8, 4, 1, true)
 * ```
 */
export function applySectionMatrix(
	view: Float32Array,
	values: Float32Array,
	rowStart: number,
	rowCount: number,
	columns: number,
	input: number,
	output: number,
	stride: number,
	count: number,
	strict: boolean,
): void {
	if (strict) {
		for (let row = 0; row < count; row += 1) {
			const source = input + row * columns
			const destination = output + row * stride
			for (let out = 0; out < rowCount; out += 1) {
				const base = (rowStart + out) * columns
				let sum = 0
				for (let column = 0; column < columns; column += 1) {
					sum += (view[source + column] ?? 0) * (values[base + column] ?? 0)
				}
				view[destination + out] = Math.fround(sum)
			}
		}
		return
	}
	for (let row = 0; row < count; row += 1) {
		const source = input + row * columns
		const destination = output + row * stride
		for (let out = 0; out < rowCount; out += 1) {
			const base = (rowStart + out) * columns
			let sum = 0
			for (let column = 0; column < columns; column += 1) {
				sum = Math.fround(
					sum + Math.fround((view[source + column] ?? 0) * (values[base + column] ?? 0)),
				)
			}
			view[destination + out] = sum
		}
	}
}

/**
 * Validates a `TrainPlan` against a decoder architecture, refusing mismatched modes, invalid
 * segment widths, out-of-range layer indices, or unsupported targets with the `ARGUMENT` code.
 *
 * @param plan - The training plan to validate
 * @param architecture - The decoder architecture the plan targets
 *
 * @example
 * ```ts
 * checkTrainPlan({ mode: 'adapter', adapter: { rank: 4, alpha: 8 } }, architecture)
 * ```
 */
export function checkTrainPlan(plan: TrainPlan, architecture: Architecture): void {
	if (plan.mode !== 'adapter' && plan.mode !== 'section') {
		throw new InferError(
			`A training plan selects mode "adapter" or "section"; it received ${quoteFaultText(String(plan.mode))}.`,
			{ code: 'ARGUMENT', context: { mode: plan.mode } },
		)
	}
	if (plan.segment !== undefined && !isPositiveInteger(plan.segment)) {
		throw new InferError(
			`A training plan segment width must be a positive integer; it received ${renderNumber(plan.segment)}.`,
			{ code: 'ARGUMENT', context: { segment: plan.segment } },
		)
	}
	if (plan.mode === 'adapter') {
		if (plan.section !== undefined) {
			throw new InferError('An adapter training plan cannot also carry section settings.', {
				code: 'ARGUMENT',
			})
		}
		const adapter = plan.adapter
		if (adapter === undefined) {
			throw new InferError('An adapter training plan requires adapter settings.', {
				code: 'ARGUMENT',
			})
		}
		if (!isPositiveInteger(adapter.rank) || !isPositiveNumber(adapter.alpha)) {
			throw new InferError(
				`An adapter training plan requires positive integer rank and positive finite alpha; it received rank ${renderNumber(adapter.rank)} and alpha ${renderNumber(adapter.alpha)}.`,
				{ code: 'ARGUMENT', context: { rank: adapter.rank, alpha: adapter.alpha } },
			)
		}
		if (
			adapter.seed !== undefined &&
			(!isNonNegativeInteger(adapter.seed) || !Number.isSafeInteger(adapter.seed))
		) {
			throw new InferError(
				`An adapter training plan seed must be a non-negative safe integer; it received ${renderNumber(adapter.seed)}.`,
				{ code: 'ARGUMENT', context: { seed: adapter.seed } },
			)
		}
		if (adapter.layers !== undefined) {
			const seen = new Set<number>()
			for (const layer of adapter.layers) {
				if (
					!Number.isInteger(layer) ||
					layer < 0 ||
					layer >= architecture.layers ||
					seen.has(layer)
				) {
					throw new InferError(
						`An adapter training plan layer ${renderNumber(layer)} is duplicated or outside 0..${architecture.layers - 1}.`,
						{ code: 'ARGUMENT', context: { layer, layers: architecture.layers } },
					)
				}
				seen.add(layer)
			}
			if (adapter.layers.length === 0) {
				throw new InferError('An adapter training plan requires at least one layer.', {
					code: 'ARGUMENT',
				})
			}
		}
		if (adapter.targets !== undefined) {
			if (adapter.targets.length === 0 || !adapter.targets.every(isAdapterTarget)) {
				throw new InferError(
					'An adapter training plan targets list must hold supported adapter stems.',
					{
						code: 'ARGUMENT',
					},
				)
			}
		}
		return
	}
	if (plan.adapter !== undefined) {
		throw new InferError('A section training plan cannot also carry adapter settings.', {
			code: 'ARGUMENT',
		})
	}
	const section = plan.section
	if (section === undefined) {
		throw new InferError('A section training plan requires section settings.', {
			code: 'ARGUMENT',
		})
	}
	if (section.interval !== undefined && !isPositiveInteger(section.interval)) {
		throw new InferError(
			`A section rotation interval must be a positive integer; it received ${renderNumber(section.interval)}.`,
			{ code: 'ARGUMENT', context: { interval: section.interval } },
		)
	}
	if (section.blocks !== undefined) {
		if (section.interval === undefined) {
			throw new InferError('Section rotation blocks require a positive rotation interval.', {
				code: 'ARGUMENT',
			})
		}
		if (!isPositiveInteger(section.blocks) || section.blocks > architecture.layers) {
			throw new InferError(
				`Section rotation blocks must be an integer from 1 to ${architecture.layers}; it received ${renderNumber(section.blocks)}.`,
				{ code: 'ARGUMENT', context: { blocks: section.blocks, layers: architecture.layers } },
			)
		}
	}
	const sectionFields = attempt(() => {
		const { format, stochastic, seed } = section
		return { format, stochastic, seed }
	})
	if (!sectionFields.success) {
		throw new InferError('A section training plan property threw while being read.', {
			code: 'ARGUMENT',
		})
	}
	const { format, stochastic, seed } = sectionFields.value
	if (format !== undefined && !isSectionFormat(format)) {
		const rendered = isString(format)
			? quoteFaultText(format)
			: isNumber(format) || isBoolean(format)
				? String(format)
				: `of type ${typeof format}`
		throw new InferError(
			`A section overlay format must be F32, BF16, or Q8_0; it received ${rendered}.`,
			{ code: 'ARGUMENT' },
		)
	}
	if (stochastic !== undefined && !isBoolean(stochastic)) {
		const rendered = isString(stochastic)
			? quoteFaultText(stochastic)
			: isNumber(stochastic)
				? String(stochastic)
				: `of type ${typeof stochastic}`
		throw new InferError(
			`A section stochastic rounding switch must be a boolean; it received ${rendered}.`,
			{ code: 'ARGUMENT' },
		)
	}
	if (seed !== undefined && !isSeed(seed)) {
		throw new InferError(
			`A section dither seed must be an integer from 0 to ${SEED_LIMIT}; it received ${renderNumber(seed)}.`,
			{ code: 'ARGUMENT', ...(isNumber(seed) ? { context: { seed } } : {}) },
		)
	}
	if (section.layers !== undefined) {
		const seen = new Set<number>()
		for (const layer of section.layers) {
			if (
				!Number.isInteger(layer) ||
				layer < 0 ||
				layer >= architecture.layers ||
				seen.has(layer)
			) {
				throw new InferError(
					`A section training plan layer ${renderNumber(layer)} is duplicated or outside 0..${architecture.layers - 1}.`,
					{ code: 'ARGUMENT', context: { layer, layers: architecture.layers } },
				)
			}
			seen.add(layer)
		}
	}
	if (section.targets !== undefined) {
		if (section.targets.length === 0 || !section.targets.every(isSectionTarget)) {
			throw new InferError(
				'A section training plan targets list must hold supported section stems.',
				{
					code: 'ARGUMENT',
				},
			)
		}
	}
}

/**
 * Validates a `TokenSpan` against the context token limit and vocabulary size, refusing invalid
 * lengths, prompt boundaries, token ids, or loss scales with the `ARGUMENT` code.
 *
 * @param example - The token span to validate
 * @param limit - The context's maximum sequence length
 * @param vocabulary - The architecture's vocabulary size
 *
 * @example
 * ```ts
 * checkTokenSpan({ tokens: Uint32Array.of(1, 2, 3), prompt: 1 }, 16, 32)
 * ```
 */
export function checkTokenSpan(example: TokenSpan, limit: number, vocabulary: number): void {
	if (
		!isUint32Array(example.tokens) ||
		example.tokens.length < 2 ||
		example.tokens.length > limit
	) {
		throw new InferError(
			`A training example needs 2 to ${limit} tokens; it received ${isUint32Array(example.tokens) ? example.tokens.length : typeof example.tokens}.`,
			{
				code: 'ARGUMENT',
				context: { length: isUint32Array(example.tokens) ? example.tokens.length : 0, limit },
			},
		)
	}
	if (!isPositiveInteger(example.prompt) || example.prompt >= example.tokens.length) {
		throw new InferError(
			`A training example prompt must be an integer from 1 to ${example.tokens.length - 1}; it received ${renderNumber(example.prompt)}.`,
			{ code: 'ARGUMENT', context: { prompt: example.prompt, length: example.tokens.length } },
		)
	}
	if (example.scale !== undefined && !isPositiveNumber(example.scale)) {
		throw new InferError(
			`A training example scale must be a positive finite number; it received ${renderNumber(example.scale)}.`,
			{ code: 'ARGUMENT', context: { scale: example.scale } },
		)
	}
	for (let index = 0; index < example.tokens.length; index += 1) {
		const token = example.tokens[index] ?? vocabulary
		if (token >= vocabulary) {
			throw new InferError(
				`Token ${token} at position ${index} lies outside the vocabulary of ${vocabulary} tokens.`,
				{ code: 'ARGUMENT', context: { index, token, vocabulary } },
			)
		}
	}
}

/**
 * Validates an `OptimizerStep` record, refusing invalid step indices, rates, moment decays,
 * epsilon, clip bounds, or gradient scales with the `ARGUMENT` code.
 *
 * @param update - The optimizer step configuration to validate
 *
 * @example
 * ```ts
 * checkOptimizerStep({ step: 1, rate: 1e-4, decay: 0.01, first: 0.9, second: 0.999, epsilon: 1e-8, clip: 1 })
 * ```
 */
export function checkOptimizerStep(update: OptimizerStep): void {
	checkFaults(
		[
			[
				{ step: update.step },
				isPositiveInteger(update.step),
				`its step is ${renderNumber(update.step)}, not a positive integer`,
			],
			[
				{ rate: update.rate },
				isFiniteNumber(update.rate) && update.rate >= 0,
				`its rate is ${renderNumber(update.rate)}, not a non-negative finite number`,
			],
			[
				{ decay: update.decay },
				isFiniteNumber(update.decay) && update.decay >= 0,
				`its decay is ${renderNumber(update.decay)}, not a non-negative finite number`,
			],
			[
				{ first: update.first },
				isFiniteNumber(update.first) && update.first >= 0 && update.first < 1,
				`its first is ${renderNumber(update.first)}, not in [0, 1)`,
			],
			[
				{ second: update.second },
				isFiniteNumber(update.second) && update.second >= 0 && update.second < 1,
				`its second is ${renderNumber(update.second)}, not in [0, 1)`,
			],
			[
				{ epsilon: update.epsilon },
				isPositiveNumber(update.epsilon),
				`its epsilon is ${renderNumber(update.epsilon)}, not a positive finite number`,
			],
			[
				{ clip: update.clip },
				isFiniteNumber(update.clip) && update.clip >= 0,
				`its clip is ${renderNumber(update.clip)}, not a non-negative finite number`,
			],
			[
				{ scale: update.scale },
				update.scale === undefined || isPositiveNumber(update.scale),
				`its scale is ${renderNumber(update.scale)}, not a positive finite number`,
			],
		],
		(named) => `An optimizer step refuses: ${named}.`,
	)
}

/**
 * Resolves the canonical ordered adapter targets applicable to one decoder block mixer.
 *
 * @param architecture - The decoder architecture
 * @param layer - The zero-based decoder block index
 * @param targets - Optional caller-selected target stems
 * @returns The ordered adapter targets that belong to the block's mixer
 *
 * @example
 * ```ts
 * resolveAdapterTargets(architecture, 0).includes('ffn_down') // true
 * ```
 */
export function resolveAdapterTargets(
	architecture: Architecture,
	layer: number,
	targets?: readonly AdapterTarget[],
): readonly AdapterTarget[] {
	const mixer = computeMixers(architecture)[layer]
	if (mixer === undefined) return []
	const table = BLOCK_TENSORS[architecture.family][mixer]
	const allowed = targets === undefined ? ADAPTER_TARGETS : targets
	const set = new Set<AdapterTarget>(allowed)
	return ADAPTER_TARGETS.filter(
		(target) => set.has(target) && Object.hasOwn(table, `${target}.weight`),
	)
}

/**
 * Resolves the canonical ordered full-rank section targets applicable to one decoder block layer.
 *
 * @param architecture - The decoder architecture
 * @param layer - The zero-based decoder block index
 * @param targets - Optional caller-selected section stems
 * @returns The ordered section targets that belong to the block's mixer
 *
 * @example
 * ```ts
 * resolveSectionTargets(architecture, 0).includes('ffn_down') // true
 * ```
 */
export function resolveSectionTargets(
	architecture: Architecture,
	layer: number,
	targets?: readonly SectionTarget[],
): readonly SectionTarget[] {
	const mixer = computeMixers(architecture)[layer]
	if (mixer === undefined) return []
	const table = BLOCK_TENSORS[architecture.family][mixer]
	const allowed = targets === undefined ? SECTION_TARGETS : targets
	const set = new Set<SectionTarget>(allowed)
	return SECTION_TARGETS.filter(
		(target) =>
			target !== 'token_embd' &&
			target !== 'output_norm' &&
			target !== 'output' &&
			set.has(target) &&
			Object.hasOwn(table, SECTION_TARGET_SUFFIXES[target]),
	)
}

/**
 * Selects `count` distinct layer indices deterministically from `pool` for a LISA rotation round.
 *
 * @param pool - Candidate decoder layer indices
 * @param count - Number of active blocks to select
 * @param round - Zero-based LISA rotation index
 * @returns Sorted selected layer indices
 *
 * @example
 * ```ts
 * selectLisaLayers([0, 1, 2, 3], 1, 0).length // 1
 * ```
 */
export function selectLisaLayers(
	pool: readonly number[],
	count: number,
	round: number,
): readonly number[] {
	const clamped = Math.min(count, pool.length)
	if (clamped >= pool.length) return [...pool].toSorted((left, right) => left - right)
	const copy = [...pool]
	const next = seededRandom((round + 1) * 2_654_435_761)
	for (let index = 0; index < clamped; index += 1) {
		const pick = index + Math.floor(next() * (copy.length - index))
		const chosen = copy[pick] ?? 0
		copy[pick] = copy[index] ?? 0
		copy[index] = chosen
	}
	return copy.slice(0, clamped).toSorted((left, right) => left - right)
}

/**
 * Fills a LoRA `down` (`lora_a`) matrix with deterministic Kaiming-uniform values in
 * `[-1 / sqrt(columns), 1 / sqrt(columns)]`.
 *
 * @param down - The `[rank, columns]` row-major `F32` array to populate
 * @param columns - The input fan-in width
 * @param seed - The deterministic PRNG seed
 *
 * @example
 * ```ts
 * const down = new Float32Array(8)
 * fillAdapterDown(down, 4, 7)
 * ```
 */
export function fillAdapterDown(down: Float32Array, columns: number, seed: number): void {
	const bound = 1 / Math.sqrt(columns)
	const next = seededRandom(seed)
	for (let index = 0; index < down.length; index += 1) {
		down[index] = Math.fround((next() * 2 - 1) * bound)
	}
}

/**
 * Widens a contiguous row slice `[rowStart, rowStart + rowCount)` from one or more frozen base
 * `MatrixLayout` runs in kernel memory into a fresh `Float32Array` without mutating the memory.
 *
 * @param memory - The kernel memory holding frozen base weights
 * @param runs - The matrix's runs in row order
 * @param columns - The matrix's column count
 * @param rowStart - First row to extract
 * @param rowCount - Number of rows to extract
 * @returns A fresh `[rowCount, columns]` `Float32Array`
 *
 * @example
 * ```ts
 * readBaseMatrix(memory, [weights.embedding], 8, 0, 2).length // 16
 * ```
 */
export function readBaseMatrix(
	memory: WebAssembly.Memory,
	runs: readonly MatrixLayout[],
	columns: number,
	rowStart: number,
	rowCount: number,
): Float32Array {
	const bytes = new Uint8Array(memory.buffer)
	const out = new Float32Array(rowCount * columns)
	const slices = sliceMatrixRuns(runs, columns, rowStart, rowCount)
	for (const [run, relRow] of slices) {
		const { elements, bytes: blockBytes } = GGUF_BLOCKS[run.format]
		const byteLen = (run.rows * columns * blockBytes) / elements
		const widened = widenTensor(bytes.subarray(run.offset, run.offset + byteLen), run.format)
		out.set(widened, relRow * columns)
	}
	return out
}

/**
 * Slices a fused matrix's `MatrixLayout` runs to the sub-runs intersecting `[rowStart, rowStart +
 * rowCount)`, returning each sub-run paired with its row offset relative to `rowStart`.
 *
 * @param runs - The matrix's runs in row order
 * @param columns - The matrix's column count
 * @param rowStart - First row of the requested slice
 * @param rowCount - Number of rows in the requested slice
 * @returns Intersecting sub-runs paired with their relative row offset
 *
 * @example
 * ```ts
 * sliceMatrixRuns([{ offset: 0, format: 'F32', rows: 8 }], 4, 2, 4)[0]?.[0].rows // 4
 * ```
 */
export function sliceMatrixRuns(
	runs: readonly MatrixLayout[],
	columns: number,
	rowStart: number,
	rowCount: number,
): ReadonlyArray<readonly [run: MatrixLayout, offset: number]> {
	const rowEnd = rowStart + rowCount
	const out: Array<readonly [MatrixLayout, number]> = []
	let cursor = 0
	for (let index = 0; index < runs.length; index += 1) {
		const run = runs[index]
		if (run === undefined) continue
		const runStart = cursor
		const runEnd = cursor + run.rows
		cursor = runEnd
		const lo = Math.max(runStart, rowStart)
		const hi = Math.min(runEnd, rowEnd)
		if (hi <= lo) continue
		const { elements, bytes } = GGUF_BLOCKS[run.format]
		const rowBytes = (columns / elements) * bytes
		out.push([
			{
				offset: run.offset + (lo - runStart) * rowBytes,
				format: run.format,
				rows: hi - lo,
			},
			lo - rowStart,
		])
	}
	return out
}

/**
 * Mixes a 32-bit integer through the Murmur3 `fmix32` finalizer into an unsigned 32-bit integer.
 *
 * @param value - The integer to mix; only its low 32 bits count
 * @returns The mixed unsigned 32-bit integer
 *
 * @example
 * ```ts
 * mixHash(0) // 0
 * mixHash(1) === mixHash(1 + 2 ** 32) // true
 * ```
 */
export function mixHash(value: number): number {
	const first = Math.imul(value ^ (value >>> 16), 0x85eb_ca6b)
	const second = Math.imul(first ^ (first >>> 13), 0xc2b2_ae35)
	return (second ^ (second >>> 16)) >>> 0
}

/**
 * Computes the stateless counter-seeded dither word of one tensor element at one optimizer step, so
 * every host that encodes the same element at the same step draws the same word.
 *
 * @param seed - The base seed
 * @param step - The optimizer step
 * @param tensor - The tensor ordinal, such as the one `computeSectionOrdinal` returns
 * @param index - The element index within the tensor
 * @returns An unsigned 32-bit integer from 0 to 4294967295
 *
 * @example
 * ```ts
 * computeDither(7, 10, 3, 0) === computeDither(7, 10, 3, 0) // true
 * computeDither(7, 10, 3, 0) === computeDither(8, 10, 3, 0) // false
 * ```
 */
export function computeDither(seed: number, step: number, tensor: number, index: number): number {
	const stepped = mixHash(((seed ^ 0x9e37_79b9) + Math.imul(step, 0x85eb_ca6b)) | 0)
	const placed = mixHash(stepped ^ Math.imul(tensor, 0xc2b2_ae35))
	return mixHash((placed + Math.imul(index, 0x27d4_eb2f)) | 0)
}

/**
 * Computes the ordinal of one decoder block's section target, `layer * SECTION_TARGETS.length` plus
 * the target's position in `SECTION_TARGETS`, so every backward host keys the same tensor alike.
 *
 * @param layer - The zero-based decoder block index
 * @param target - The section target stem
 * @returns The non-negative tensor ordinal
 *
 * @example
 * ```ts
 * computeSectionOrdinal(0, 'token_embd') // 0
 * computeSectionOrdinal(1, 'token_embd') === SECTION_TARGETS.length // true
 * ```
 */
export function computeSectionOrdinal(layer: number, target: SectionTarget): number {
	return layer * SECTION_TARGETS.length + SECTION_TARGETS.indexOf(target)
}

/**
 * Encodes a full-rank `Float32Array` tensor into a compact inactive overlay (`F32`, `BF16`, or
 * `Q8_0`), falling back to `BF16` when `Q8_0` is requested on a width that is not a multiple of 32.
 *
 * @remarks
 * Without `dither`, `BF16` rounds to nearest even and `Q8_0` rounds each scaled lane to nearest.
 * With `dither`, both round stochastically on the `computeDither` word of each element, so the
 * encoded value is unbiased in expectation. A value `BF16` already represents, `±0`, `Infinity`, and
 * `NaN` keep their exact code; a finite value past the largest finite `BF16` clamps to it rather
 * than carrying into `Infinity`. A `Q8_0` lane within `DITHER_SNAP` of a whole quantum, a lane whose
 * magnitude is its block's peak, and every lane of an all-zero block round to nearest, so a tensor
 * decoded from `Q8_0` re-encodes to the same bytes. `F32` ignores `dither`. Thrown with the
 * `ARGUMENT` code when `dither` is present but not a valid `CompactDither`.
 *
 * @param values - The `F32` tensor values of length `rows * columns`
 * @param rows - The row count
 * @param columns - The column count
 * @param format - The requested compact storage format
 * @param dither - The optional counter-seeded stochastic rounding stream
 * @returns The encoded compact tensor
 *
 * @example
 * ```ts
 * encodeCompactTensor(new Float32Array(4), 1, 4, 'BF16').format // 'BF16'
 * encodeCompactTensor(Float32Array.of(1), 1, 1, 'BF16', { seed: 7, step: 1, tensor: 0 }).halves?.[0] // 16256
 * ```
 */
export function encodeCompactTensor(
	values: Float32Array,
	rows: number,
	columns: number,
	format: SectionFormat,
	dither?: CompactDither,
): CompactTensor {
	const resolvedDither =
		dither === undefined
			? undefined
			: attempt(() => {
					if (!isRecord(dither)) return undefined
					const keys = Object.keys(dither)
					if (
						!keys.every(
							(key) => key === 'seed' || key === 'step' || key === 'tensor' || key === 'offset',
						)
					) {
						return undefined
					}
					const { seed, step, tensor, offset } = dither
					const snapshot: CompactDither = {
						seed,
						step,
						tensor,
						...(offset === undefined ? {} : { offset }),
					}
					return isCompactDither(snapshot) ? snapshot : undefined
				})
	if (
		resolvedDither !== undefined &&
		(!resolvedDither.success || resolvedDither.value === undefined)
	) {
		throw new InferError(
			'A compact tensor dither needs safe integer seed, step, and tensor and an optional non-negative safe integer offset.',
			{ code: 'ARGUMENT' },
		)
	}
	const hasDither = resolvedDither?.value !== undefined
	const ditherSeed = resolvedDither?.value?.seed ?? 0
	const ditherStep = resolvedDither?.value?.step ?? 0
	const ditherTensor = resolvedDither?.value?.tensor ?? 0
	const ditherOffset = resolvedDither?.value?.offset ?? 0
	if (format === 'F32') {
		return { format: 'F32', rows, columns, floats: values.slice() }
	}
	if (format === 'Q8_0' && columns % GGUF_BLOCKS.Q8_0.elements === 0) {
		const blockElems = GGUF_BLOCKS.Q8_0.elements
		const blockBytes = GGUF_BLOCKS.Q8_0.bytes
		const totalBlocks = values.length / blockElems
		const bytes = new Uint8Array(totalBlocks * blockBytes)
		const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
		const scratch = new ArrayBuffer(4)
		const f32 = new Float32Array(scratch)
		const u32 = new Uint32Array(scratch)
		for (let block = 0; block < totalBlocks; block += 1) {
			const srcBase = block * blockElems
			const dstBase = block * blockBytes
			let peak = 0
			for (let lane = 0; lane < blockElems; lane += 1) {
				const abs = Math.abs(values[srcBase + lane] ?? 0)
				if (abs > peak) peak = abs
			}
			f32[0] = peak === 0 ? 0 : peak / 127
			const scaleBits = narrowHalf(u32[0] ?? 0)
			const scale = widenHalf(scaleBits)
			const inv = scale === 0 ? 0 : 1 / scale
			view.setUint16(dstBase, scaleBits, true)
			for (let lane = 0; lane < blockElems; lane += 1) {
				const value = values[srcBase + lane] ?? 0
				const scaled = value * inv
				const nearest = Math.round(scaled)
				const exact =
					inv === 0 || Math.abs(value) === peak || Math.abs(scaled - nearest) <= DITHER_SNAP
				const word =
					!hasDither || exact
						? 0
						: computeDither(ditherSeed, ditherStep, ditherTensor, ditherOffset + srcBase + lane)
				const q = !hasDither || exact ? nearest : Math.floor(scaled + (word >>> 8) / 16_777_216)
				view.setInt8(dstBase + 2 + lane, Math.max(-127, Math.min(127, q)))
			}
		}
		return { format: 'Q8_0', rows, columns, bytes }
	}
	const scratch = new ArrayBuffer(4)
	const f32 = new Float32Array(scratch)
	const u32 = new Uint32Array(scratch)
	const halves = new Uint16Array(values.length)
	for (let index = 0; index < values.length; index += 1) {
		f32[0] = values[index] ?? 0
		const bits = u32[0] ?? 0
		const exponent = (bits >>> 23) & 0xff
		const magnitude = bits & 0x7fff_ffff
		if (exponent === 0xff) {
			const mantissa = bits & 0x7fffff
			halves[index] = ((bits >>> 16) & 0xffff) | (mantissa !== 0 ? 0x0040 : 0)
		} else if (!hasDither) {
			const rounded = bits + 0x7fff + ((bits >>> 16) & 1)
			halves[index] = (rounded >>> 16) & 0xffff
		} else if (magnitude === 0 || (bits & 0xffff) === 0) {
			halves[index] = (bits >>> 16) & 0xffff
		} else if (magnitude >= 0x7f7f_0000) {
			halves[index] = (bits & 0x8000_0000) !== 0 ? 0xff7f : 0x7f7f
		} else {
			const draw =
				computeDither(ditherSeed, ditherStep, ditherTensor, ditherOffset + index) & 0xffff
			halves[index] = (((bits + draw) >>> 0) >>> 16) & 0xffff
		}
	}
	return { format: 'BF16', rows, columns, halves }
}

/**
 * Decodes a compact inactive overlay (`F32`, `BF16`, or `Q8_0`) back into a fresh `Float32Array`.
 *
 * @param compact - The compact tensor to decode
 * @returns The widened `Float32Array` of length `compact.rows * compact.columns`
 *
 * @example
 * ```ts
 * decodeCompactTensor(encodeCompactTensor(Float32Array.of(1, -2), 1, 2, 'BF16')).length // 2
 * ```
 */
export function decodeCompactTensor(compact: CompactTensor): Float32Array {
	if (compact.format === 'F32' && compact.floats !== undefined) {
		return compact.floats.slice()
	}
	if (compact.format === 'Q8_0' && compact.bytes !== undefined) {
		return widenTensor(compact.bytes, 'Q8_0')
	}
	const halves = compact.halves ?? new Uint16Array(0)
	const out = new Float32Array(halves.length)
	const u32 = new Uint32Array(out.buffer, out.byteOffset, halves.length)
	for (let index = 0; index < halves.length; index += 1) {
		u32[index] = (halves[index] ?? 0) << 16
	}
	return out
}

/**
 * Multiplies `F32` activation rows against one frozen quantized base matrix `W` (`Q8_0`, `Q5_0`,
 * `Q4_K`, or `Q6_K`) by widening one row at a time into transient scratch, keeping base weights
 * immutable and un-widened while preserving smooth `F32` forward activations for exact backward
 * differentiation.
 *
 * @param memory - The kernel memory holding weights and activations
 * @param format - Storage format of weight matrix `W`
 * @param weights - Byte offset of `W`
 * @param input - Element offset of the first input activation row in `memory` (`stride = columns`)
 * @param output - Element offset of the first output row in `memory`
 * @param rows - Number of rows of `W`
 * @param columns - Number of columns of `W`
 * @param count - Number of token rows
 * @param stride - Element stride between consecutive output rows
 *
 * @example
 * ```ts
 * multiplyDequantRows(memory, 'Q8_0', 0, 0, 32, 1, 32, 1, 1)
 * ```
 */
export function multiplyDequantRows(
	memory: WebAssembly.Memory,
	format: WeightFormat,
	weights: number,
	input: number,
	output: number,
	rows: number,
	columns: number,
	count: number,
	stride: number,
): void {
	const bytes = new Uint8Array(memory.buffer)
	const floats = new Float32Array(memory.buffer)
	const { elements, bytes: blockBytes } = GGUF_BLOCKS[format]
	const rowBytes = (columns / elements) * blockBytes
	for (let row = 0; row < rows; row += 1) {
		const widened = widenTensor(
			bytes.subarray(weights + row * rowBytes, weights + (row + 1) * rowBytes),
			format,
		)
		for (let tok = 0; tok < count; tok += 1) {
			const src = input + tok * columns
			let sum = 0
			for (let col = 0; col < columns; col += 1) {
				sum += (floats[src + col] ?? 0) * (widened[col] ?? 0)
			}
			floats[output + tok * stride + row] = Math.fround(sum)
		}
	}
}

/**
 * Accumulates a transposed full-rank section multiply `dX[t, c] += sum_r dY[t, r] * W[rowStart + r, c]`.
 *
 * @param dy - Upstream output gradients
 * @param dyOffset - Element offset of the first upstream row
 * @param dyStride - Element stride between consecutive upstream rows
 * @param weights - Row-major `F32` section matrix `[totalRows, columns]`
 * @param rowStart - First matrix row to multiply
 * @param rowCount - Number of matrix rows to multiply
 * @param columns - Input width (`dX` row width)
 * @param dx - Destination input gradient buffer updated in place
 * @param dxOffset - Element offset of the first destination row (stride `columns`)
 * @param count - Number of token rows
 * @param strict - If `true`, accumulate in `Float64`; otherwise in `Float32`
 *
 * @example
 * ```ts
 * multiplyTransposeSection(new Float32Array(4), 0, 2, new Float32Array(4), 0, 2, 2, new Float32Array(4), 0, 2, true)
 * ```
 */
export function multiplyTransposeSection(
	dy: Float32Array,
	dyOffset: number,
	dyStride: number,
	weights: Float32Array,
	rowStart: number,
	rowCount: number,
	columns: number,
	dx: Float32Array,
	dxOffset: number,
	count: number,
	strict: boolean,
): void {
	for (let tok = 0; tok < count; tok += 1) {
		const yBase = dyOffset + tok * dyStride
		const xBase = dxOffset + tok * columns
		for (let col = 0; col < columns; col += 1) {
			let sum = dx[xBase + col] ?? 0
			for (let r = 0; r < rowCount; r += 1) {
				const prod = (dy[yBase + r] ?? 0) * (weights[(rowStart + r) * columns + col] ?? 0)
				sum = strict ? sum + prod : Math.fround(sum + Math.fround(prod))
			}
			dx[xBase + col] = Math.fround(sum)
		}
	}
}

/**
 * Accumulates the full-rank weight gradient `dW[rowStart + r, c] += sum_t dY[t, r] * X[t, c]` in
 * `Float64` before storing `Float32`.
 *
 * @param dy - Upstream output gradients
 * @param dyOffset - Element offset of the first upstream row
 * @param dyStride - Element stride between consecutive upstream rows
 * @param x - Forward input activations
 * @param xOffset - Element offset of the first input row
 * @param xStride - Element stride between consecutive input rows
 * @param grad - Weight gradient buffer `[totalRows, columns]` updated in place
 * @param rowStart - First matrix row to update
 * @param rowCount - Number of matrix rows to update
 * @param columns - Input width
 * @param count - Number of token rows
 *
 * @example
 * ```ts
 * accumulateSectionGradient(new Float32Array(4), 0, 2, new Float32Array(4), 0, 2, new Float32Array(4), 0, 2, 2, 2)
 * ```
 */
export function accumulateSectionGradient(
	dy: Float32Array,
	dyOffset: number,
	dyStride: number,
	x: Float32Array,
	xOffset: number,
	xStride: number,
	grad: Float32Array,
	rowStart: number,
	rowCount: number,
	columns: number,
	count: number,
): void {
	for (let r = 0; r < rowCount; r += 1) {
		const gBase = (rowStart + r) * columns
		for (let col = 0; col < columns; col += 1) {
			let sum = grad[gBase + col] ?? 0
			for (let tok = 0; tok < count; tok += 1) {
				sum += (dy[dyOffset + tok * dyStride + r] ?? 0) * (x[xOffset + tok * xStride + col] ?? 0)
			}
			grad[gBase + col] = Math.fround(sum)
		}
	}
}

/**
 * Runs exact LoRA backward for one adapted projection: recomputes `H = X * A^T`, accumulates
 * `dB += factor * dY^T * H`, `dH = factor * dY * B`, `dA += dH^T * X`, and `dX += dH * A`.
 *
 * @param x - Forward input activations
 * @param xOffset - Element offset of the first input row
 * @param xStride - Element stride between consecutive input rows
 * @param dy - Upstream output gradients
 * @param dyOffset - Element offset of the first upstream row
 * @param dyStride - Element stride between consecutive upstream rows
 * @param dx - Input gradient buffer accumulated in place
 * @param dxOffset - Element offset of the first `dX` row
 * @param dxStride - Element stride between consecutive `dX` rows
 * @param down - LoRA `lora_a` weights `[rank, columns]`
 * @param up - LoRA `lora_b` weights `[rows, rank]`
 * @param dDown - LoRA `lora_a` gradient accumulator `[rank, columns]`
 * @param dUp - LoRA `lora_b` gradient accumulator `[rows, rank]`
 * @param rows - Output projection width
 * @param columns - Input projection width
 * @param rank - LoRA rank
 * @param factor - Effective scaling factor `scale * alpha / rank`
 * @param count - Number of token rows
 *
 * @example
 * ```ts
 * backwardAdapterPair(new Float32Array(4), 0, 2, new Float32Array(4), 0, 2, new Float32Array(4), 0, 2, new Float32Array(2), new Float32Array(2), new Float32Array(2), new Float32Array(2), 2, 2, 1, 1, 2)
 * ```
 */
export function backwardAdapterPair(
	x: Float32Array,
	xOffset: number,
	xStride: number,
	dy: Float32Array,
	dyOffset: number,
	dyStride: number,
	dx: Float32Array,
	dxOffset: number,
	dxStride: number,
	down: Float32Array,
	up: Float32Array,
	dDown: Float32Array,
	dUp: Float32Array,
	rows: number,
	columns: number,
	rank: number,
	factor: number,
	count: number,
): void {
	if (factor === 0 || count === 0) return
	const hidden = new Float64Array(count * rank)
	const dHidden = new Float64Array(count * rank)
	for (let tok = 0; tok < count; tok += 1) {
		const xBase = xOffset + tok * xStride
		const yBase = dyOffset + tok * dyStride
		const hBase = tok * rank
		for (let r = 0; r < rank; r += 1) {
			const aBase = r * columns
			let hSum = 0
			for (let c = 0; c < columns; c += 1) {
				hSum += (x[xBase + c] ?? 0) * (down[aBase + c] ?? 0)
			}
			hidden[hBase + r] = hSum
			let dhSum = 0
			for (let out = 0; out < rows; out += 1) {
				dhSum += (dy[yBase + out] ?? 0) * (up[out * rank + r] ?? 0)
			}
			dHidden[hBase + r] = factor * dhSum
		}
	}
	for (let out = 0; out < rows; out += 1) {
		const bBase = out * rank
		for (let r = 0; r < rank; r += 1) {
			let sum = dUp[bBase + r] ?? 0
			for (let tok = 0; tok < count; tok += 1) {
				sum += factor * (dy[dyOffset + tok * dyStride + out] ?? 0) * (hidden[tok * rank + r] ?? 0)
			}
			dUp[bBase + r] = Math.fround(sum)
		}
	}
	for (let r = 0; r < rank; r += 1) {
		const aBase = r * columns
		for (let c = 0; c < columns; c += 1) {
			let sum = dDown[aBase + c] ?? 0
			for (let tok = 0; tok < count; tok += 1) {
				sum += (dHidden[tok * rank + r] ?? 0) * (x[xOffset + tok * xStride + c] ?? 0)
			}
			dDown[aBase + c] = Math.fround(sum)
		}
	}
	for (let tok = 0; tok < count; tok += 1) {
		const dxBase = dxOffset + tok * dxStride
		const dhBase = tok * rank
		for (let c = 0; c < columns; c += 1) {
			let sum = dx[dxBase + c] ?? 0
			for (let r = 0; r < rank; r += 1) {
				sum += (dHidden[dhBase + r] ?? 0) * (down[r * columns + c] ?? 0)
			}
			dx[dxBase + c] = Math.fround(sum)
		}
	}
}

/**
 * Runs exact RMS normalization backward over contiguous rows using `Float64` reductions, writing
 * `dX` and optionally accumulating the shared gain gradient `dGain`.
 *
 * @param x - Forward pre-normalization input rows
 * @param xOffset - Element offset of the first input row
 * @param dy - Upstream post-normalization gradients
 * @param dyOffset - Element offset of the first upstream gradient row
 * @param gain - Normalization gain vector (`width` elements)
 * @param gainOffset - Element offset of the gain vector
 * @param dx - Output input-gradient buffer
 * @param dxOffset - Element offset of the first output row
 * @param dGain - Optional gain gradient accumulator (`width` elements)
 * @param rows - Number of rows to differentiate
 * @param width - Width of each row
 * @param epsilon - Variance stability floor
 *
 * @example
 * ```ts
 * backwardNormRows(Float32Array.of(1, 2), 0, Float32Array.of(1, 0), 0, Float32Array.of(1, 1), 0, new Float32Array(2), 0, undefined, 1, 2, 1e-5)
 * ```
 */
export function backwardNormRows(
	x: Float32Array,
	xOffset: number,
	dy: Float32Array,
	dyOffset: number,
	gain: Float32Array,
	gainOffset: number,
	dx: Float32Array,
	dxOffset: number,
	dGain: Float32Array | undefined,
	rows: number,
	width: number,
	epsilon: number,
): void {
	const gainAcc = dGain === undefined ? undefined : new Float64Array(width)
	for (let row = 0; row < rows; row += 1) {
		const xBase = xOffset + row * width
		const yBase = dyOffset + row * width
		const outBase = dxOffset + row * width
		const scale = computeRowScale(x, xBase, width, epsilon)
		let dot = 0
		for (let lane = 0; lane < width; lane += 1) {
			const xv = x[xBase + lane] ?? 0
			const dyv = dy[yBase + lane] ?? 0
			const gv = gain[gainOffset + lane] ?? 0
			dot += gv * dyv * xv
			if (gainAcc !== undefined) {
				gainAcc[lane] = (gainAcc[lane] ?? 0) + dyv * xv * scale
			}
		}
		const coeff = ((scale * scale) / width) * dot
		for (let lane = 0; lane < width; lane += 1) {
			const xv = x[xBase + lane] ?? 0
			const dyv = dy[yBase + lane] ?? 0
			const gv = gain[gainOffset + lane] ?? 0
			dx[outBase + lane] = Math.fround(scale * (gv * dyv - coeff * xv))
		}
	}
	if (dGain !== undefined && gainAcc !== undefined) {
		for (let lane = 0; lane < width; lane += 1) {
			dGain[lane] = Math.fround((dGain[lane] ?? 0) + (gainAcc[lane] ?? 0))
		}
	}
}

/**
 * Runs exact SwiGLU backward for `y = silu(g) * u`, computing `dGate` and `dUp` in double precision
 * before storing `Float32`.
 *
 * @param gate - Pre-SiLU gate values `g`
 * @param up - Multiplicand values `u`
 * @param dy - Upstream output gradients
 * @param dGate - Output gradient buffer for `g`
 * @param dUp - Output gradient buffer for `u`
 * @param length - Number of elements
 * @param strict - If `true`, exponentiates through `exponentiate`; otherwise through `Math.exp`
 *
 * @example
 * ```ts
 * backwardSwiGLU(Float32Array.of(0), Float32Array.of(1), Float32Array.of(1), new Float32Array(1), new Float32Array(1), 1, true)
 * ```
 */
export function backwardSwiGLU(
	gate: Float32Array,
	up: Float32Array,
	dy: Float32Array,
	dGate: Float32Array,
	dUp: Float32Array,
	length: number,
	strict: boolean,
): void {
	for (let index = 0; index < length; index += 1) {
		const g = gate[index] ?? 0
		const u = up[index] ?? 0
		const grad = dy[index] ?? 0
		const sig = computeSigmoid(g, strict)
		dUp[index] = Math.fround(grad * g * sig)
		dGate[index] = Math.fround(grad * u * sig * (1 + g * (1 - sig)))
	}
}

/**
 * Runs exact in-place RoPE backward (`-theta` transpose) over query or key head gradients for both
 * interleaved (`llama`) and partial half-split/multi-axis (`qwen35`) rotary layouts.
 *
 * @param dx - Query or key head gradients rotated in place
 * @param base - Element offset of row 0, head 0
 * @param stride - Element stride between consecutive token rows
 * @param heads - Number of heads per token row
 * @param head - Width of each head
 * @param rotary - Number of leading rotary elements per head
 * @param interleaved - True for adjacent pairs `(2p, 2p+1)`; false for half-split `(p, p + rotary/2)`
 * @param table - Precomputed `Float64Array` `(cos, sin)` rotary table from `computeRotaryTable`
 * @param axes - Rotary axis map from `computeRotaryAxes`
 * @param startPosition - First token position of the segment
 * @param count - Number of token rows
 *
 * @example
 * ```ts
 * backwardRotaryRows(new Float32Array(4), 0, 4, 1, 4, 4, true, computeRotaryTable(arch, 4), [0, 0], 0, 1)
 * ```
 */
export function backwardRotaryRows(
	dx: Float32Array,
	base: number,
	stride: number,
	heads: number,
	head: number,
	rotary: number,
	interleaved: boolean,
	table: Float64Array,
	axes: readonly number[],
	startPosition: number,
	count: number,
): void {
	const half = rotary / 2
	for (let token = 0; token < count; token += 1) {
		const pos = startPosition + token
		for (let h = 0; h < heads; h += 1) {
			const headBase = base + token * stride + h * head
			for (let pair = 0; pair < half; pair += 1) {
				const value = (axes[pair] ?? 3) === 3 ? 0 : pos
				const angle = 2 * (value * half + pair)
				const cos = table[angle] ?? 1
				const sin = table[angle + 1] ?? 0
				const offA = headBase + (interleaved ? 2 * pair : pair)
				const offB = headBase + (interleaved ? 2 * pair + 1 : pair + half)
				const da = dx[offA] ?? 0
				const db = dx[offB] ?? 0
				dx[offA] = Math.fround(da * cos + db * sin)
				dx[offB] = Math.fround(db * cos - da * sin)
			}
		}
	}
}

/**
 * Runs exact per-head L2 unit normalization backward `du = r * (dy - y * (y^T * dy))` in double
 * precision over `count * heads` heads.
 *
 * @param u - Pre-unit heads
 * @param uOffset - Element offset of row 0 in `u`
 * @param uStride - Element stride between token rows in `u`
 * @param y - Post-unit heads (`y = r * u`)
 * @param yOffset - Element offset of row 0 in `y`
 * @param yStride - Element stride between token rows in `y`
 * @param dy - Upstream gradients with respect to `y`
 * @param dyOffset - Element offset of row 0 in `dy`
 * @param dyStride - Element stride between token rows in `dy`
 * @param du - Output gradients with respect to `u`
 * @param duOffset - Element offset of row 0 in `du`
 * @param duStride - Element stride between token rows in `du`
 * @param heads - Number of contiguous heads per token row
 * @param width - Width of each head
 * @param epsilon - Variance stability floor
 * @param count - Number of token rows
 *
 * @example
 * ```ts
 * backwardUnitRows(Float32Array.of(3, 4), 0, 2, Float32Array.of(0.6, 0.8), 0, 2, Float32Array.of(1, 0), 0, 2, new Float32Array(2), 0, 2, 1, 2, 1e-6, 1)
 * ```
 */
export function backwardUnitRows(
	u: Float32Array,
	uOffset: number,
	uStride: number,
	y: Float32Array,
	yOffset: number,
	yStride: number,
	dy: Float32Array,
	dyOffset: number,
	dyStride: number,
	du: Float32Array,
	duOffset: number,
	duStride: number,
	heads: number,
	width: number,
	epsilon: number,
	count: number,
): void {
	for (let token = 0; token < count; token += 1) {
		for (let h = 0; h < heads; h += 1) {
			const uBase = uOffset + token * uStride + h * width
			const yBase = yOffset + token * yStride + h * width
			const dyBase = dyOffset + token * dyStride + h * width
			const duBase = duOffset + token * duStride + h * width
			let squares = 0
			let dot = 0
			for (let lane = 0; lane < width; lane += 1) {
				const uv = u[uBase + lane] ?? 0
				const yv = y[yBase + lane] ?? 0
				const dyv = dy[dyBase + lane] ?? 0
				squares += uv * uv
				dot += yv * dyv
			}
			const r = 1 / Math.sqrt(squares + epsilon)
			for (let lane = 0; lane < width; lane += 1) {
				const yv = y[yBase + lane] ?? 0
				const dyv = dy[dyBase + lane] ?? 0
				du[duBase + lane] = Math.fround(r * (dyv - yv * dot))
			}
		}
	}
}

/**
 * Runs exact causal 4-tap depthwise `conv1d` plus inline `SiLU` backward for one segment, updating
 * the 3-row future `dsFuture` carry buffer in place for the preceding segment.
 *
 * @param preConv - Pre-convolution channel rows `[count, channels]`
 * @param convSum - Pre-SiLU convolution sums `[count, channels]`
 * @param windowIn - Saved 3-row pre-convolution window entering the segment `[3, channels]`
 * @param taps - Convolution tap weights `[channels, 4]` (`oldest, older, old, own`)
 * @param dy - Upstream post-SiLU channel gradients `[count, channels]`
 * @param dsFuture - Incoming 3-row future `ds` carry `[3, channels]`, overwritten with outgoing carry
 * @param dx - Output pre-convolution channel gradients `[count, channels]`
 * @param dTaps - Optional tap weight gradient accumulator `[channels, 4]`
 * @param count - Number of token rows in this segment
 * @param channels - Number of channels
 * @param strict - If `true`, exponentiates through `exponentiate`; otherwise through `Math.exp`
 *
 * @example
 * ```ts
 * backwardConvolveRows(new Float32Array(2), new Float32Array(2), new Float32Array(6), new Float32Array(8), new Float32Array(2), new Float64Array(6), new Float32Array(2), undefined, 1, 2, true)
 * ```
 */
export function backwardConvolveRows(
	preConv: Float32Array,
	convSum: Float32Array,
	windowIn: Float32Array,
	taps: Float32Array,
	dy: Float32Array,
	dsFuture: Float64Array,
	dx: Float32Array,
	dTaps: Float32Array | undefined,
	count: number,
	channels: number,
	strict: boolean,
): void {
	const dsAll = new Float64Array((count + 3) * channels)
	for (let c = 0; c < channels; c += 1) {
		const wBase = c * CONVOLUTION_TAPS
		const w0 = taps[wBase] ?? 0
		const w1 = taps[wBase + 1] ?? 0
		const w2 = taps[wBase + 2] ?? 0
		const w3 = taps[wBase + 3] ?? 0
		for (let t = 0; t < count; t += 1) {
			const s = convSum[t * channels + c] ?? 0
			const sig = computeSigmoid(s, strict)
			const siluPrime = sig * (1 + s * (1 - sig))
			dsAll[t * channels + c] = (dy[t * channels + c] ?? 0) * siluPrime
		}
		for (let k = 0; k < 3; k += 1) {
			dsAll[(count + k) * channels + c] = dsFuture[k * channels + c] ?? 0
		}
		if (dTaps !== undefined) {
			let dw0 = 0
			let dw1 = 0
			let dw2 = 0
			let dw3 = 0
			for (let t = 0; t < count; t += 1) {
				const ds = dsAll[t * channels + c] ?? 0
				const x0 =
					t - 3 < 0 ? (windowIn[t * channels + c] ?? 0) : (preConv[(t - 3) * channels + c] ?? 0)
				const x1 =
					t - 2 < 0
						? (windowIn[(t + 1) * channels + c] ?? 0)
						: (preConv[(t - 2) * channels + c] ?? 0)
				const x2 =
					t - 1 < 0
						? (windowIn[(t + 2) * channels + c] ?? 0)
						: (preConv[(t - 1) * channels + c] ?? 0)
				const x3 = preConv[t * channels + c] ?? 0
				dw0 += ds * x0
				dw1 += ds * x1
				dw2 += ds * x2
				dw3 += ds * x3
			}
			dTaps[wBase] = Math.fround((dTaps[wBase] ?? 0) + dw0)
			dTaps[wBase + 1] = Math.fround((dTaps[wBase + 1] ?? 0) + dw1)
			dTaps[wBase + 2] = Math.fround((dTaps[wBase + 2] ?? 0) + dw2)
			dTaps[wBase + 3] = Math.fround((dTaps[wBase + 3] ?? 0) + dw3)
		}
		for (let t = 0; t < count; t += 1) {
			const sum =
				w3 * (dsAll[t * channels + c] ?? 0) +
				w2 * (dsAll[(t + 1) * channels + c] ?? 0) +
				w1 * (dsAll[(t + 2) * channels + c] ?? 0) +
				w0 * (dsAll[(t + 3) * channels + c] ?? 0)
			dx[t * channels + c] = Math.fround(sum)
		}
		for (let k = 0; k < 3; k += 1) {
			dsFuture[k * channels + c] = dsAll[k * channels + c] ?? 0
		}
	}
}

/**
 * Runs exact reverse-time Gated DeltaNet recurrence backward across one segment, handling both
 * `keys === values` and grouped `values > keys` (`h % keys`) head reductions and updating `dState`
 * in place for cross-segment handoff.
 *
 * @param q - Unit query heads `[count, keys * head]`
 * @param k - Unit key heads `[count, keys * head]`
 * @param v - Value heads `[count, values * head]`
 * @param beta - Post-sigmoid beta gates `[count, values]`
 * @param decay - Post-exponential decay factors `[count, values]`
 * @param trajS - Recomputed state trajectory `[(count + 1), values, head, head]`
 * @param dOut - Upstream recurrence output gradients `[count, values * head]`
 * @param dState - Incoming future state adjoint `[values, head, head]`, overwritten with outgoing `dS_prev`
 * @param dq - Output query gradients `[count, keys * head]` (zeroed before accumulation)
 * @param dk - Output key gradients `[count, keys * head]` (zeroed before accumulation)
 * @param dv - Output value gradients `[count, values * head]`
 * @param dBeta - Output beta gate gradients `[count, values]`
 * @param dDecay - Output decay factor gradients `[count, values]`
 * @param count - Number of token rows in this segment
 * @param keys - Number of key/query heads (`Gk`)
 * @param values - Number of value heads (`Gv`)
 * @param head - Width of each head
 *
 * @example
 * ```ts
 * backwardDeltaRecur(new Float32Array(4), new Float32Array(4), new Float32Array(4), new Float32Array(1), new Float32Array(1), new Float32Array(32), new Float32Array(4), new Float64Array(16), new Float32Array(4), new Float32Array(4), new Float32Array(4), new Float32Array(1), new Float32Array(1), 1, 1, 1, 4)
 * ```
 */
export function backwardDeltaRecur(
	q: Float32Array,
	k: Float32Array,
	v: Float32Array,
	beta: Float32Array,
	decay: Float32Array,
	trajS: Float32Array,
	dOut: Float32Array,
	dState: Float64Array,
	dq: Float32Array,
	dk: Float32Array,
	dv: Float32Array,
	dBeta: Float32Array,
	dDecay: Float32Array,
	count: number,
	keys: number,
	values: number,
	head: number,
): void {
	const scale = 1 / Math.sqrt(head)
	const headSq = head * head
	const stateStep = values * headSq
	const dqAcc = new Float64Array(count * keys * head)
	const dkAcc = new Float64Array(count * keys * head)
	const dSWork = new Float64Array(dState.length)
	for (let index = 0; index < dState.length; index += 1) {
		dSWork[index] = dState[index] ?? 0
	}
	const diff = new Float64Array(head)
	const corr = new Float64Array(head)
	for (let t = count - 1; t >= 0; t -= 1) {
		for (let h = 0; h < values; h += 1) {
			const g = h % keys
			const qBase = (t * keys + g) * head
			const kBase = (t * keys + g) * head
			const vBase = (t * values + h) * head
			const oBase = (t * values + h) * head
			const betaVal = beta[t * values + h] ?? 0
			const gammaVal = decay[t * values + h] ?? 0
			const sPrevBase = t * stateStep + h * headSq
			const sCurrBase = (t + 1) * stateStep + h * headSq
			const dSBase = h * headSq
			for (let line = 0; line < head; line += 1) {
				const doVal = scale * (dOut[oBase + line] ?? 0)
				const rowOff = line * head
				for (let col = 0; col < head; col += 1) {
					dqAcc[qBase + col] =
						(dqAcc[qBase + col] ?? 0) + doVal * (trajS[sCurrBase + rowOff + col] ?? 0)
					dSWork[dSBase + rowOff + col] =
						(dSWork[dSBase + rowOff + col] ?? 0) + doVal * (q[qBase + col] ?? 0)
				}
			}
			for (let line = 0; line < head; line += 1) {
				const rowOff = line * head
				let pred = 0
				for (let col = 0; col < head; col += 1) {
					pred += gammaVal * (trajS[sPrevBase + rowOff + col] ?? 0) * (k[kBase + col] ?? 0)
				}
				const dVal = (v[vBase + line] ?? 0) - pred
				diff[line] = dVal
				corr[line] = betaVal * dVal
			}
			let dBetaAcc = 0
			let dGammaAcc = 0
			for (let line = 0; line < head; line += 1) {
				const rowOff = line * head
				let dc = 0
				for (let col = 0; col < head; col += 1) {
					dc += (dSWork[dSBase + rowOff + col] ?? 0) * (k[kBase + col] ?? 0)
				}
				dv[vBase + line] = Math.fround(betaVal * dc)
				dBetaAcc += dc * (diff[line] ?? 0)
				const dp = -betaVal * dc
				const cLine = corr[line] ?? 0
				for (let col = 0; col < head; col += 1) {
					const sPrevVal = trajS[sPrevBase + rowOff + col] ?? 0
					const sPrimeVal = gammaVal * sPrevVal
					const dSVal = dSWork[dSBase + rowOff + col] ?? 0
					dkAcc[kBase + col] = (dkAcc[kBase + col] ?? 0) + dSVal * cLine + sPrimeVal * dp
					const dSPrimeVal = dSVal + dp * (k[kBase + col] ?? 0)
					dGammaAcc += dSPrimeVal * sPrevVal
					dSWork[dSBase + rowOff + col] = gammaVal * dSPrimeVal
				}
			}
			dBeta[t * values + h] = Math.fround(dBetaAcc)
			dDecay[t * values + h] = Math.fround(dGammaAcc)
		}
	}
	for (let index = 0; index < dq.length; index += 1) {
		dq[index] = Math.fround(dqAcc[index] ?? 0)
		dk[index] = Math.fround(dkAcc[index] ?? 0)
	}
	for (let index = 0; index < dState.length; index += 1) {
		dState[index] = dSWork[index] ?? 0
	}
}

/**
 * Runs exact beta sigmoid and decay softplus (`z > 20` piecewise derivative) backward for a delta
 * block segment, optionally accumulating `ssm_dt` (`dBias`) and `ssm_a` (`dFactor`) gradients.
 *
 * @param alphaRaw - Pre-softplus raw alpha projections `[count, values]`
 * @param betaSig - Post-sigmoid beta values `[count, values]`
 * @param bias - Value head decay bias `ssm_dt.bias` `[values]`
 * @param factor - Value head decay factor `ssm_a` `[values]`
 * @param dBeta - Upstream gradients with respect to `betaSig` `[count, values]`
 * @param dDecay - Upstream gradients with respect to `gamma` `[count, values]`
 * @param dBetaRaw - Output gradients with respect to raw beta `[count, values]`
 * @param dAlphaRaw - Output gradients with respect to raw alpha `[count, values]`
 * @param dBias - Optional gradient accumulator for `ssm_dt.bias` `[values]`
 * @param dFactor - Optional gradient accumulator for `ssm_a` `[values]`
 * @param count - Number of token rows
 * @param values - Number of value heads
 * @param strict - If `true`, exponentiates through `exponentiate`; otherwise through `Math.exp`
 *
 * @example
 * ```ts
 * backwardDeltaDecay(Float32Array.of(0), Float32Array.of(0.5), Float32Array.of(0), Float32Array.of(-1), Float32Array.of(1), Float32Array.of(1), new Float32Array(1), new Float32Array(1), undefined, undefined, 1, 1, true)
 * ```
 */
export function backwardDeltaDecay(
	alphaRaw: Float32Array,
	betaSig: Float32Array,
	bias: Float32Array,
	factor: Float32Array,
	dBeta: Float32Array,
	dDecay: Float32Array,
	dBetaRaw: Float32Array,
	dAlphaRaw: Float32Array,
	dBias: Float32Array | undefined,
	dFactor: Float32Array | undefined,
	count: number,
	values: number,
	strict: boolean,
): void {
	const biasAcc = dBias === undefined ? undefined : new Float64Array(values)
	const factorAcc = dFactor === undefined ? undefined : new Float64Array(values)
	for (let t = 0; t < count; t += 1) {
		for (let h = 0; h < values; h += 1) {
			const idx = t * values + h
			const b = betaSig[idx] ?? 0
			dBetaRaw[idx] = Math.fround((dBeta[idx] ?? 0) * b * (1 - b))
			const bVal = bias[h] ?? 0
			const aVal = factor[h] ?? 0
			const z = (alphaRaw[idx] ?? 0) + bVal
			const sp = computeSoftplus(z, strict)
			const gamma = strict ? exponentiate(sp * aVal) : Math.exp(sp * aVal)
			const dGamma = dDecay[idx] ?? 0
			const ds = dGamma * gamma * aVal
			const spPrime = z > 20 ? 1 : computeSigmoid(z, strict)
			const dAlpha = ds * spPrime
			dAlphaRaw[idx] = Math.fround(dAlpha)
			if (biasAcc !== undefined) biasAcc[h] = (biasAcc[h] ?? 0) + dAlpha
			if (factorAcc !== undefined) factorAcc[h] = (factorAcc[h] ?? 0) + dGamma * gamma * sp
		}
	}
	if (dBias !== undefined && biasAcc !== undefined) {
		for (let h = 0; h < values; h += 1) {
			dBias[h] = Math.fround((dBias[h] ?? 0) + (biasAcc[h] ?? 0))
		}
	}
	if (dFactor !== undefined && factorAcc !== undefined) {
		for (let h = 0; h < values; h += 1) {
			dFactor[h] = Math.fround((dFactor[h] ?? 0) + (factorAcc[h] ?? 0))
		}
	}
}

/**
 * Runs Flash-style tiled causal GQA attention backward (`ATTEND_TILE = 32`, zero `O(L^2)` storage)
 * for one query segment `[startPos, startPos + count)`, writing `dq` and accumulating into
 * `dKTotal` and `dVTotal`.
 *
 * @param q - Rotated query heads `[count, queries * head]`
 * @param kCache - Buffer holding full causal key cache
 * @param kBase - Element offset of position 0 in `kCache`
 * @param vCache - Buffer holding full causal value cache
 * @param vBase - Element offset of position 0 in `vCache`
 * @param attended - Forward attended output `[count, queries * head]`
 * @param statsM - Saved per-query-head max logit `[count * queries]`
 * @param statsL - Saved per-query-head softmax denominator `[count * queries]`
 * @param dAttended - Upstream gradients with respect to `attended` `[count, queries * head]`
 * @param dq - Output query gradients `[count, queries * head]`
 * @param dKTotal - Full-sequence key gradient accumulator `[L, groups * head]`
 * @param dVTotal - Full-sequence value gradient accumulator `[L, groups * head]`
 * @param startPos - Sequence position of token 0 in this segment
 * @param count - Number of query rows in this segment
 * @param queries - Number of query heads
 * @param groups - Number of key-value head groups
 * @param head - Width of each head
 * @param strict - If `true`, exponentiates through `exponentiate`; otherwise through `Math.exp`
 *
 * @example
 * ```ts
 * backwardAttentionTile(new Float32Array(4), new Float32Array(4), 0, new Float32Array(4), 0, new Float32Array(4), new Float64Array(1), Float64Array.of(1), new Float32Array(4), new Float32Array(4), new Float64Array(4), new Float64Array(4), 0, 1, 1, 1, 4, true)
 * ```
 */
export function backwardAttentionTile(
	q: Float32Array,
	kCache: Float32Array,
	kBase: number,
	vCache: Float32Array,
	vBase: number,
	attended: Float32Array,
	statsM: Float64Array,
	statsL: Float64Array,
	dAttended: Float32Array,
	dq: Float32Array,
	dKTotal: Float64Array,
	dVTotal: Float64Array,
	startPos: number,
	count: number,
	queries: number,
	groups: number,
	head: number,
	strict: boolean,
): void {
	const ratio = queries / groups
	const scale = 1 / Math.sqrt(head)
	const qWidth = queries * head
	const kvSpan = groups * head
	const dDot = new Float64Array(count * queries)
	for (let r = 0; r < count; r += 1) {
		for (let h = 0; h < queries; h += 1) {
			const off = r * qWidth + h * head
			let dot = 0
			for (let lane = 0; lane < head; lane += 1) {
				dot += (attended[off + lane] ?? 0) * (dAttended[off + lane] ?? 0)
			}
			dDot[r * queries + h] = dot
		}
	}
	const dqAcc = new Float64Array(count * qWidth)
	const maxKeyEnd = startPos + count
	for (let tileStart = 0; tileStart < maxKeyEnd; tileStart += ATTEND_TILE) {
		const tileEnd = Math.min(tileStart + ATTEND_TILE, maxKeyEnd)
		for (let r = 0; r < count; r += 1) {
			const t = startPos + r
			const keyLimit = Math.min(tileEnd, t + 1)
			if (keyLimit <= tileStart) continue
			for (let h = 0; h < queries; h += 1) {
				const g = Math.floor(h / ratio)
				const qOff = r * qWidth + h * head
				const m = statsM[r * queries + h] ?? 0
				const l = statsL[r * queries + h] ?? 1
				const dVal = dDot[r * queries + h] ?? 0
				for (let u = tileStart; u < keyLimit; u += 1) {
					const kvOff = u * kvSpan + g * head
					let scoreDot = 0
					let dvDot = 0
					for (let lane = 0; lane < head; lane += 1) {
						scoreDot += (q[qOff + lane] ?? 0) * (kCache[kBase + kvOff + lane] ?? 0)
						dvDot += (dAttended[qOff + lane] ?? 0) * (vCache[vBase + kvOff + lane] ?? 0)
					}
					const shifted = scoreDot * scale - m
					const prob = (strict ? exponentiate(shifted) : Math.exp(shifted)) / l
					const ds = prob * (dvDot - dVal) * scale
					for (let lane = 0; lane < head; lane += 1) {
						const da = dAttended[qOff + lane] ?? 0
						const kVal = kCache[kBase + kvOff + lane] ?? 0
						const qVal = q[qOff + lane] ?? 0
						dVTotal[kvOff + lane] = (dVTotal[kvOff + lane] ?? 0) + prob * da
						dqAcc[qOff + lane] = (dqAcc[qOff + lane] ?? 0) + ds * kVal
						dKTotal[kvOff + lane] = (dKTotal[kvOff + lane] ?? 0) + ds * qVal
					}
				}
			}
		}
	}
	for (let index = 0; index < dq.length; index += 1) {
		dq[index] = Math.fround(dqAcc[index] ?? 0)
	}
}

/**
 * Applies one decoupled AdamW parameter update in place using precomputed gradient scale and
 * global-norm clip scale.
 *
 * @param values - Trainable `F32` parameter values updated in place
 * @param grad - Accumulated `F32` parameter gradients
 * @param first - First-moment `F32` buffer updated in place
 * @param second - Second-moment `F32` buffer updated in place
 * @param update - Optimizer hyperparameters
 * @param gradScale - Batch gradient multiplier (`update.scale ?? 1`)
 * @param clipScale - Global L2 norm clip multiplier in `(0, 1]`
 * @param localStep - 1-based step count used for bias correction
 *
 * @example
 * ```ts
 * stepAdamW(Float32Array.of(1), Float32Array.of(0.1), new Float32Array(1), new Float32Array(1), { step: 1, rate: 0.01, decay: 0, first: 0.9, second: 0.999, epsilon: 1e-8, clip: 1 }, 1, 1, 1)
 * ```
 */
export function stepAdamW(
	values: Float32Array,
	grad: Float32Array,
	first: Float32Array,
	second: Float32Array,
	update: OptimizerStep,
	gradScale: number,
	clipScale: number,
	localStep: number,
): void {
	const { rate, decay, first: beta1, second: beta2, epsilon } = update
	const corr1 = 1 - beta1 ** localStep
	const corr2 = 1 - beta2 ** localStep
	const scale = gradScale * clipScale
	const retain = 1 - rate * decay
	for (let index = 0; index < values.length; index += 1) {
		const g = (grad[index] ?? 0) * scale
		const m = beta1 * (first[index] ?? 0) + (1 - beta1) * g
		const v = beta2 * (second[index] ?? 0) + (1 - beta2) * g * g
		first[index] = Math.fround(m)
		second[index] = Math.fround(v)
		const mHat = Math.fround(m) / corr1
		const vHat = Math.fround(v) / corr2
		values[index] = Math.fround(
			(values[index] ?? 0) * retain - (rate * mHat) / (Math.sqrt(vHat) + epsilon),
		)
	}
}

/**
 * Computes a deterministic SHA-256 digest over a canonical header string and ordered `Float32Array`
 * payloads for exported adapter or section descriptors.
 *
 * @param header - Canonical UTF-8 descriptor header
 * @param arrays - Ordered `Float32Array` tensors included in the digest
 * @returns The 64-character lowercase hexadecimal SHA-256 digest
 *
 * @example
 * ```ts
 * (await digestParameterPayload('adapter', [Float32Array.of(1, 2)])).length // 64
 * ```
 */
export async function digestParameterPayload(
	header: string,
	arrays: readonly Float32Array[],
): Promise<Digest> {
	const parts: Uint8Array[] = [UTF8_ENCODER.encode(header)]
	for (const array of arrays) {
		parts.push(new Uint8Array(array.buffer, array.byteOffset, array.byteLength))
	}
	return digestBytes(joinBytes(parts))
}

/**
 * Computes the round region layout for an executor context: directly after `weightsLength` for
 * slot 0 (`offset` absent or `0`), or directly after the slot's private workspace when `offset > 0`.
 *
 * @param context - The executor context
 * @param weightsLength - The byte length of the base weight layout
 * @returns The slot's disjoint `RoundLayout`
 *
 * @example
 * ```ts
 * computeContextRound(context, weights.length).states >= weights.length // true
 * ```
 */
export function computeContextRound(context: ExecutorContext, weightsLength: number): RoundLayout {
	const offset = context.offset ?? 0
	return computeRoundLayout(
		context.architecture,
		offset === 0
			? weightsLength
			: 4 * (offset + computeMemoryLength(context.architecture, context.limit)),
	)
}

/**
 * Computes disjoint per-slot workspace offsets and total byte length for a shared-weight
 * `WebAssembly.Memory` holding one read-only base weight copy and `slots` concurrent workspaces.
 *
 * @param architecture - The decoder architecture shape
 * @param limit - The maximum sequence rows per slot
 * @param weightsLength - The byte end of the single read-only base weight region
 * @param slots - The positive integer number of concurrent slots sharing the weights
 * @returns The ordered 32-bit float element offsets and total byte length
 *
 * @example
 * ```ts
 * computeSharedPoolLayout(architecture, 128, weights.length, 4).offsets[0] // 0
 * ```
 */
export function computeSharedPoolLayout(
	architecture: Architecture,
	limit: number,
	weightsLength: number,
	slots: number,
): SharedPoolLayout {
	checkCount(slots, 'A shared pool', 'slots')
	const round0 = computeRoundLayout(architecture, weightsLength)
	const workspaceBytes = 4 * computeMemoryLength(architecture, limit)
	const roundBytes = computeRoundLayout(architecture, 0).length
	const strideBytes = alignOffset(workspaceBytes + roundBytes, 4 * MEMORY_ALIGNMENT)
	const firstExtraByte = alignOffset(round0.length, 4 * MEMORY_ALIGNMENT)
	const offsets = Array.from({ length: slots }, (_, index) =>
		index === 0 ? 0 : (firstExtraByte + (index - 1) * strideBytes) / 4,
	)
	const length = slots === 1 ? round0.length : firstExtraByte + (slots - 1) * strideBytes
	return { offsets, length }
}

/**
 * Computes the stored byte width of one attention key or value row of `span` elements (`groups * head`)
 * under a paged `CacheFormat` (`F32`, `F16`, or `Q8_0`).
 *
 * @param span - The number of elements per key or value row (`groups * head`)
 * @param format - The paged attention KV storage format
 * @returns The row byte width
 *
 * @example
 * ```ts
 * computeCacheRowBytes(192, 'F32') // 768
 * computeCacheRowBytes(192, 'F16') // 384
 * computeCacheRowBytes(192, 'Q8_0') // 204
 * ```
 */
export function computeCacheRowBytes(span: number, format: CacheFormat): number {
	if (format === 'F32') return span * 4
	if (format === 'F16') return span * 2
	return Math.ceil(span / 32) * 2 + span
}

/**
 * Computes the total byte size of one physical paged attention KV block storing `block` token rows
 * of keys and values across every attention block in `architecture`.
 *
 * @param architecture - The decoder architecture shape
 * @param block - The number of token rows per physical page
 * @param format - The paged attention KV storage format
 * @returns The page byte length (`0` if the architecture holds no attention blocks)
 *
 * @example
 * ```ts
 * computeCachePageBytes(architecture, 16, 'F16') * 2 === computeCachePageBytes(architecture, 16, 'F32') // true
 * ```
 */
export function computeCachePageBytes(
	architecture: Architecture,
	block: number,
	format: CacheFormat,
): number {
	const attentionLayers = computeMixers(architecture).filter(
		(mixer) => mixer === 'attention',
	).length
	const span = architecture.groups * architecture.head
	return 2 * attentionLayers * block * computeCacheRowBytes(span, format)
}

/**
 * Encodes and writes one key or value row of `span` floats into a physical `BatchPage` at
 * `(layerRank, isValue, inPage)` in `page.format` (`F32`, `F16`, or `Q8_0`).
 *
 * @param page - The physical KV page written to
 * @param layerRank - The zero-based attention-block index
 * @param isValue - If `true`, writes into the layer's value slice; if `false`, into its key slice
 * @param inPage - The zero-based token slot inside `[0, page.block)`
 * @param source - The source `Float32Array` holding the row
 * @param offset - The element offset of the row's first value in `source`
 * @param span - The number of elements (`groups * head`)
 *
 * @example
 * ```ts
 * writeCacheRow(page, 0, false, 0, Float32Array.of(1, 2, 3, 4), 0, 4)
 * ```
 */
export function writeCacheRow(
	page: BatchPage,
	layerRank: number,
	isValue: boolean,
	inPage: number,
	source: Float32Array,
	offset: number,
	span: number,
): void {
	const baseByte = ((layerRank * 2 + (isValue ? 1 : 0)) * page.block + inPage) * page.stride
	if (page.format === 'F32') {
		new Float32Array(page.buffer, baseByte, span).set(source.subarray(offset, offset + span))
		return
	}
	const view = new DataView(page.buffer, baseByte, page.stride)
	if (page.format === 'F16') {
		for (let index = 0; index < span; index += 1) {
			view.setUint16(index * 2, narrowHalf(readFloatBits(source[offset + index] ?? 0)), true)
		}
		return
	}
	const blocks = Math.ceil(span / 32)
	let cursor = 0
	for (let block = 0; block < blocks; block += 1) {
		const start = block * 32
		const count = Math.min(32, span - start)
		let peak = 0
		for (let index = 0; index < count; index += 1) {
			const magnitude = Math.abs(source[offset + start + index] ?? 0)
			if (magnitude > peak) peak = magnitude
		}
		const step = peak / 127
		const scaleBits = narrowHalf(readFloatBits(roundHalf(step)))
		const inverse = step === 0 ? 0 : 1 / step
		view.setUint16(cursor, scaleBits, true)
		cursor += 2
		for (let index = 0; index < count; index += 1) {
			const scaled = Math.fround((source[offset + start + index] ?? 0) * inverse)
			const quantized = Math.max(-128, Math.min(127, roundAway(scaled)))
			view.setInt8(cursor + index, quantized)
		}
		cursor += count
	}
}

/**
 * Reads and decodes one key or value row of `span` floats from a physical `BatchPage` at
 * `(layerRank, isValue, inPage)` into `target` starting at `offset`.
 *
 * @param page - The physical KV page read from
 * @param layerRank - The zero-based attention-block index
 * @param isValue - If `true`, reads the layer's value slice; if `false`, its key slice
 * @param inPage - The zero-based token slot inside `[0, page.block)`
 * @param target - The destination `Float32Array`
 * @param offset - The element offset in `target`
 * @param span - The number of elements (`groups * head`)
 *
 * @example
 * ```ts
 * readCacheRow(page, 0, false, 0, new Float32Array(4), 0, 4)
 * ```
 */
export function readCacheRow(
	page: BatchPage,
	layerRank: number,
	isValue: boolean,
	inPage: number,
	target: Float32Array,
	offset: number,
	span: number,
): void {
	const baseByte = ((layerRank * 2 + (isValue ? 1 : 0)) * page.block + inPage) * page.stride
	if (page.format === 'F32') {
		target.set(new Float32Array(page.buffer, baseByte, span), offset)
		return
	}
	const view = new DataView(page.buffer, baseByte, page.stride)
	if (page.format === 'F16') {
		for (let index = 0; index < span; index += 1) {
			target[offset + index] = widenHalf(view.getUint16(index * 2, true))
		}
		return
	}
	const blocks = Math.ceil(span / 32)
	let cursor = 0
	for (let block = 0; block < blocks; block += 1) {
		const start = block * 32
		const count = Math.min(32, span - start)
		const scale = widenHalf(view.getUint16(cursor, true))
		cursor += 2
		for (let index = 0; index < count; index += 1) {
			target[offset + start + index] = Math.fround(view.getInt8(cursor + index) * scale)
		}
		cursor += count
	}
}

/**
 * Computes causal GQA attention for one contiguous request span `[rowOffset, rowOffset + count)`
 * inside a coalesced batch activation slab over paged KV blocks in `F32`, `F16`, or `Q8_0`.
 *
 * @remarks
 * Under `F32`, matches `attendRows` bit for bit: sequential `Float64` query-key dot products scaled
 * by `1 / Math.sqrt(head)`, `computeMasses(scores, strict)` softmax weights, and `Float64` weighted
 * value sums divided by total mass before storing `Float32`.
 *
 * @param view - The kernel memory's `Float32Array` view
 * @param architecture - The decoder architecture shape
 * @param strict - If `true`, uses `exponentiate`; if `false`, `Math.exp`
 * @param queriesBase - Element offset of the projected activation slab (`activations + projected`)
 * @param attendedBase - Element offset of the attended output slab (`activations + attended`)
 * @param rowOffset - First row index of this span inside the packed batch slab
 * @param count - Number of rows in this span
 * @param past - Number of previously cached positions preceding this span
 * @param pages - Ordered physical KV pages covering positions `0 .. past + count - 1`
 * @param layerRank - Zero-based attention-block index
 *
 * @example
 * ```ts
 * attendPagedSpan(view, architecture, true, queriesBase, attendedBase, 0, 1, 0, pages, 0)
 * ```
 */
export function attendPagedSpan(
	view: Float32Array,
	architecture: Architecture,
	strict: boolean,
	queriesBase: number,
	attendedBase: number,
	rowOffset: number,
	count: number,
	past: number,
	pages: readonly BatchPage[],
	layerRank: number,
): void {
	const { queries, groups, head } = architecture
	const projection = computeProjection(architecture)
	const span = groups * head
	const width = queries * head
	const ratio = queries / groups
	const scale = 1 / Math.sqrt(head)
	const totalPositions = past + count
	const firstPage = pages[0]
	const block = firstPage?.block ?? 1
	const format = firstPage?.format ?? 'F32'

	// Materialize decoded key/value rows once for quantized formats; read directly from F32 page views.
	const keyScratch = format === 'F32' ? undefined : new Float32Array(totalPositions * span)
	const valScratch = format === 'F32' ? undefined : new Float32Array(totalPositions * span)
	if (keyScratch !== undefined && valScratch !== undefined) {
		for (let pos = 0; pos < totalPositions; pos += 1) {
			const pageIdx = Math.floor(pos / block)
			const inPage = pos - pageIdx * block
			const page = pages[pageIdx]
			if (page === undefined) continue
			readCacheRow(page, layerRank, false, inPage, keyScratch, pos * span, span)
			readCacheRow(page, layerRank, true, inPage, valScratch, pos * span, span)
		}
	}
	const keyViews =
		format === 'F32'
			? pages.map(
					(page) =>
						new Float32Array(
							page.buffer,
							layerRank * 2 * page.block * page.stride,
							page.block * span,
						),
				)
			: undefined
	const valViews =
		format === 'F32'
			? pages.map(
					(page) =>
						new Float32Array(
							page.buffer,
							(layerRank * 2 + 1) * page.block * page.stride,
							page.block * span,
						),
				)
			: undefined

	const scores = new Float64Array(totalPositions)
	const accum = new Float64Array(head)
	for (let token = 0; token < count; token += 1) {
		const row = rowOffset + token
		const positions = past + token + 1
		const pageCount = Math.ceil(positions / block)
		for (let index = 0; index < queries; index += 1) {
			const group = Math.floor(index / ratio)
			const queryOffset = queriesBase + row * projection + index * head
			const groupOffset = group * head
			if (keyViews === undefined && keyScratch !== undefined) {
				for (let pos = 0; pos < positions; pos += 1) {
					const kBase = pos * span + groupOffset
					let dot = 0
					for (let lane = 0; lane < head; lane += 1) {
						dot += (view[queryOffset + lane] ?? 0) * (keyScratch[kBase + lane] ?? 0)
					}
					scores[pos] = dot * scale
				}
			} else if (keyViews !== undefined) {
				let pos = 0
				for (let pageIdx = 0; pageIdx < pageCount; pageIdx += 1) {
					const kPage = keyViews[pageIdx]
					const rowsInPage = Math.min(block, positions - pos)
					if (kPage === undefined) {
						for (let r = 0; r < rowsInPage; r += 1) {
							scores[pos] = 0
							pos += 1
						}
						continue
					}
					for (let r = 0; r < rowsInPage; r += 1) {
						const kBase = r * span + groupOffset
						let dot = 0
						for (let lane = 0; lane < head; lane += 1) {
							dot += (view[queryOffset + lane] ?? 0) * (kPage[kBase + lane] ?? 0)
						}
						scores[pos] = dot * scale
						pos += 1
					}
				}
			}
			let peak = Number.NEGATIVE_INFINITY
			for (let pos = 0; pos < positions; pos += 1) {
				const value = scores[pos] ?? 0
				if (value > peak) peak = value
			}
			let mass = 0
			for (let pos = 0; pos < positions; pos += 1) {
				const delta = (scores[pos] ?? 0) - peak
				const weight = strict ? exponentiate(delta) : Math.exp(delta)
				scores[pos] = weight
				mass += weight
			}
			accum.fill(0)
			if (valViews === undefined && valScratch !== undefined) {
				for (let pos = 0; pos < positions; pos += 1) {
					const weight = scores[pos] ?? 0
					const vBase = pos * span + groupOffset
					for (let lane = 0; lane < head; lane += 1) {
						accum[lane] = (accum[lane] ?? 0) + weight * (valScratch[vBase + lane] ?? 0)
					}
				}
			} else if (valViews !== undefined) {
				let pos = 0
				for (let pageIdx = 0; pageIdx < pageCount; pageIdx += 1) {
					const vPage = valViews[pageIdx]
					const rowsInPage = Math.min(block, positions - pos)
					if (vPage === undefined) {
						pos += rowsInPage
						continue
					}
					for (let r = 0; r < rowsInPage; r += 1) {
						const weight = scores[pos] ?? 0
						const vBase = r * span + groupOffset
						for (let lane = 0; lane < head; lane += 1) {
							accum[lane] = (accum[lane] ?? 0) + weight * (vPage[vBase + lane] ?? 0)
						}
						pos += 1
					}
				}
			}
			const targetOffset = attendedBase + row * width + index * head
			for (let lane = 0; lane < head; lane += 1) {
				view[targetOffset + lane] = (accum[lane] ?? 0) / mass
			}
		}
	}
}

/**
 * Advances one hybrid delta block over a contiguous request span `[rowOffset, rowOffset + count)`
 * inside a coalesced batch activation slab, mutating that request's exclusive `F32` `window` and
 * `matrix` state buffers in place.
 *
 * @remarks
 * Mirrors `DeltaMixer.#advance` (`convolveRows`, `writeUnitRows`, `computeSigmoid`, `computeDecay`,
 * and `recurRows` 4-lane `Math.fround` recurrence) bit for bit without touching other slots' state.
 *
 * @param view - The kernel memory's `Float32Array` view
 * @param architecture - The hybrid decoder architecture shape
 * @param strict - If `true`, uses `exponentiate`; if `false`, `Math.exp`
 * @param projectedBase - Element offset of the fused delta projection slab (`activations + projected`)
 * @param gatedBase - Element offset of the gated output slab (`activations + gated`)
 * @param rowOffset - First row index of this span inside the packed batch slab
 * @param count - Number of rows in this span
 * @param tapsByte - Byte offset of `ssm_conv1d.weight` in kernel memory
 * @param biasByte - Byte offset of `ssm_dt.bias` in kernel memory
 * @param decayByte - Byte offset of `ssm_a` in kernel memory
 * @param window - The slot's exclusive `F32` convolution window buffer (mutated in place)
 * @param matrix - The slot's exclusive `F32` recurrent state matrix buffer (mutated in place)
 * @param convOverride - Optional out-of-band `ssm_conv1d` section override
 * @param biasOverride - Optional out-of-band `ssm_dt` section override
 * @param factorOverride - Optional out-of-band `ssm_a` section override
 *
 * @example
 * ```ts
 * stepDeltaSpan(view, architecture, true, projectedBase, gatedBase, 0, 1, tapsByte, biasByte, decayByte, window, matrix)
 * ```
 */
export function stepDeltaSpan(
	view: Float32Array,
	architecture: Architecture,
	strict: boolean,
	projectedBase: number,
	gatedBase: number,
	rowOffset: number,
	count: number,
	tapsByte: number,
	biasByte: number,
	decayByte: number,
	window: Float32Array,
	matrix: Float32Array,
	convOverride?: Float32Array,
	biasOverride?: Float32Array,
	factorOverride?: Float32Array,
): void {
	const { delta, epsilon } = architecture
	if (delta === undefined) return
	const { keys, values, head } = delta
	const channels = computeChannels(delta)
	const stride = computeDeltaProjection(delta)
	const inner = values * head
	const spanStart = projectedBase + rowOffset * stride
	const tapsOffset = tapsByte / 4

	// 1. Causal 4-tap depthwise convolution + SiLU updating exclusive `window`.
	for (let channel = 0; channel < channels; channel += 1) {
		const tapBase = channel * CONVOLUTION_TAPS
		const oldest =
			convOverride === undefined ? (view[tapsOffset + tapBase] ?? 0) : (convOverride[tapBase] ?? 0)
		const older =
			convOverride === undefined
				? (view[tapsOffset + tapBase + 1] ?? 0)
				: (convOverride[tapBase + 1] ?? 0)
		const old =
			convOverride === undefined
				? (view[tapsOffset + tapBase + 2] ?? 0)
				: (convOverride[tapBase + 2] ?? 0)
		const own =
			convOverride === undefined
				? (view[tapsOffset + tapBase + 3] ?? 0)
				: (convOverride[tapBase + 3] ?? 0)
		let first = window[channel] ?? 0
		let second = window[channels + channel] ?? 0
		let third = window[2 * channels + channel] ?? 0
		for (let token = 0; token < count; token += 1) {
			const at = spanStart + token * stride + channel
			const input = view[at] ?? 0
			const sum = oldest * first + older * second + old * third + own * input
			view[at] = sum / (1 + (strict ? exponentiate(-sum) : Math.exp(-sum)))
			first = second
			second = third
			third = input
		}
		window[channel] = first
		window[channels + channel] = second
		window[2 * channels + channel] = third
	}

	// 2. Unit L2 normalization on Q and K heads, plus beta sigmoid and alpha decay.
	const biases = biasByte / 4
	const factors = decayByte / 4
	for (let token = 0; token < count; token += 1) {
		const row = spanStart + token * stride
		writeUnitRows(view, row, 2 * keys, head, epsilon)
		const betas = row + channels + inner
		const alphas = betas + values
		for (let index = 0; index < values; index += 1) {
			view[betas + index] = computeSigmoid(view[betas + index] ?? 0, strict)
			const bias =
				biasOverride === undefined ? (view[biases + index] ?? 0) : (biasOverride[index] ?? 0)
			const factor =
				factorOverride === undefined ? (view[factors + index] ?? 0) : (factorOverride[index] ?? 0)
			view[alphas + index] = computeDecay(view[alphas + index] ?? 0, bias, factor, strict)
		}
	}

	// 3. Gated delta recurrence matching `recurRows` / `decayLine` / `correctLine` 4-lane rounding.
	const scale = Math.fround(1 / Math.sqrt(head))
	for (let index = 0; index < values; index += 1) {
		const lane = (index % keys) * head
		const cells = index * head * head
		for (let token = 0; token < count; token += 1) {
			const row = spanStart + token * stride
			const query = row + lane
			const key = row + keys * head + lane
			const value = row + 2 * keys * head + index * head
			const beta = view[row + channels + inner + index] ?? 0
			const decay = view[row + channels + inner + values + index] ?? 0
			const target = gatedBase + 2 * (rowOffset + token) * inner + inner + index * head
			for (let line = 0; line < head; line += 1) {
				const cell = cells + line * head
				let dOne = 0
				let dTwo = 0
				let dThree = 0
				let dFour = 0
				for (let column = 0; column < head; column += 4) {
					const at = cell + column
					const f1 = Math.fround((matrix[at] ?? 0) * decay)
					const f2 = Math.fround((matrix[at + 1] ?? 0) * decay)
					const f3 = Math.fround((matrix[at + 2] ?? 0) * decay)
					const f4 = Math.fround((matrix[at + 3] ?? 0) * decay)
					matrix[at] = f1
					matrix[at + 1] = f2
					matrix[at + 2] = f3
					matrix[at + 3] = f4
					dOne = Math.fround(dOne + Math.fround(f1 * (view[key + column] ?? 0)))
					dTwo = Math.fround(dTwo + Math.fround(f2 * (view[key + column + 1] ?? 0)))
					dThree = Math.fround(dThree + Math.fround(f3 * (view[key + column + 2] ?? 0)))
					dFour = Math.fround(dFour + Math.fround(f4 * (view[key + column + 3] ?? 0)))
				}
				const predicted = Math.fround(Math.fround(dOne + dTwo) + Math.fround(dThree + dFour))
				const change = Math.fround(Math.fround((view[value + line] ?? 0) - predicted) * beta)
				let cOne = 0
				let cTwo = 0
				let cThree = 0
				let cFour = 0
				for (let column = 0; column < head; column += 4) {
					const at = cell + column
					const f1 = Math.fround(
						(matrix[at] ?? 0) + Math.fround(change * (view[key + column] ?? 0)),
					)
					const f2 = Math.fround(
						(matrix[at + 1] ?? 0) + Math.fround(change * (view[key + column + 1] ?? 0)),
					)
					const f3 = Math.fround(
						(matrix[at + 2] ?? 0) + Math.fround(change * (view[key + column + 2] ?? 0)),
					)
					const f4 = Math.fround(
						(matrix[at + 3] ?? 0) + Math.fround(change * (view[key + column + 3] ?? 0)),
					)
					matrix[at] = f1
					matrix[at + 1] = f2
					matrix[at + 2] = f3
					matrix[at + 3] = f4
					cOne = Math.fround(cOne + Math.fround(f1 * (view[query + column] ?? 0)))
					cTwo = Math.fround(cTwo + Math.fround(f2 * (view[query + column + 1] ?? 0)))
					cThree = Math.fround(cThree + Math.fround(f3 * (view[query + column + 2] ?? 0)))
					cFour = Math.fround(cFour + Math.fround(f4 * (view[query + column + 3] ?? 0)))
				}
				const readout = Math.fround(Math.fround(cOne + cTwo) + Math.fround(cThree + cFour))
				view[target + line] = Math.fround(readout * scale)
			}
		}
	}
}

/**
 * Computes a deterministic 128-bit hexadecimal prefix cache hash over an adapter binding key, a
 * prior block hash, and a slice of sequence entries (token ids or image embeddings).
 *
 * @param adapterKey - Canonical adapter identity (`none` or `<digest>:<scale>`)
 * @param priorHash - Hash of the preceding prefix block (`''` at root)
 * @param entries - The sequence entries belonging to this prefix block
 * @returns A 32-character lowercase hexadecimal hash
 *
 * @example
 * ```ts
 * computePrefixHash('none', '', [1, 2, 3]).length // 32
 * ```
 */
export function computePrefixHash(
	adapterKey: string,
	priorHash: string,
	entries: readonly SequenceEntry[],
): string {
	const mask = 0xffff_ffff_ffff_ffffn
	const primeA = 0x0000_0100_0000_01b3n
	const primeB = 0x0000_0100_0000_0163n
	const parts = [
		adapterKey,
		priorHash,
		...entries.map((entry) =>
			typeof entry === 'number'
				? `t:${entry}`
				: `i:${entry.digest}:${entry.grid.columns}x${entry.grid.rows}`,
		),
	]
	const payload = UTF8_ENCODER.encode(parts.join('|'))
	let hashA = 0xcbf2_9ce4_8422_2325n
	let hashB = 0x8422_2325_cbf2_9ce4n
	for (let index = 0; index < payload.length; index += 1) {
		const byte = BigInt(payload[index] ?? 0)
		hashA = ((hashA ^ byte) * primeA) & mask
		hashB = ((hashB ^ (byte + 0x9en)) * primeB) & mask
	}
	return `${hashA.toString(16).padStart(16, '0')}${hashB.toString(16).padStart(16, '0')}`
}

/**
 * Encodes a live single-precision `DeltaState` into a compact resting `DeltaSnapshot`, narrowing to
 * IEEE-754 binary16 (`'F16'`) unless any value exceeds `DELTA_SNAPSHOT_MAX` or is non-finite, in
 * which case exact single-precision arrays (`'F32'`) are preserved.
 *
 * @param state - The live delta state to snapshot
 * @returns The encoded resting snapshot
 *
 * @example
 * ```ts
 * encodeDeltaSnapshot({ past: 1, windows: [Float32Array.of(1, -2)], matrices: [Float32Array.of(0.5)] }).format // 'F16'
 * ```
 */
export function encodeDeltaSnapshot(state: DeltaState): DeltaSnapshot {
	const maxBits = readFloatBits(DELTA_SNAPSHOT_MAX)
	const combined = [...state.windows, ...state.matrices]
	const views = combined.map(
		(array) => new Uint32Array(array.buffer, array.byteOffset, array.length),
	)
	const overflow = views.some((bits) => {
		for (let index = 0; index < bits.length; index += 1) {
			if (((bits[index] ?? 0) & 0x7fff_ffff) > maxBits) return true
		}
		return false
	})
	if (overflow) {
		return {
			past: state.past,
			format: 'F32',
			windows: state.windows.map((entry) => Float32Array.from(entry)),
			matrices: state.matrices.map((entry) => Float32Array.from(entry)),
		}
	}
	const split = state.windows.length
	const encoded = views.map((bits) => {
		const out = new Uint16Array(bits.length)
		for (let index = 0; index < bits.length; index += 1) {
			out[index] = narrowHalf(bits[index] ?? 0)
		}
		return out
	})
	return {
		past: state.past,
		format: 'F16',
		windows: encoded.slice(0, split),
		matrices: encoded.slice(split),
	}
}

/**
 * Restores a resting `DeltaSnapshot` (`'F16'` or `'F32'`) into a live single-precision
 * `DeltaState`, refusing mismatched block or buffer lengths with the `ARGUMENT` code.
 *
 * @param snapshot - The resting snapshot to restore
 * @param target - The destination live `DeltaState` whose buffers are updated in place
 *
 * @example
 * ```ts
 * const target: DeltaState = { past: 0, windows: [new Float32Array(2)], matrices: [new Float32Array(1)] }
 * decodeDeltaSnapshot(encodeDeltaSnapshot({ past: 1, windows: [Float32Array.of(1, 2)], matrices: [Float32Array.of(3)] }), target)
 * ```
 */
export function decodeDeltaSnapshot(snapshot: DeltaSnapshot, target: DeltaState): void {
	const pairs: ReadonlyArray<
		readonly [
			source: ReadonlyArray<Uint16Array | Float32Array>,
			destination: readonly Float32Array[],
		]
	> = [
		[snapshot.windows, target.windows],
		[snapshot.matrices, target.matrices],
	]
	for (const [sourceList, destList] of pairs) {
		if (sourceList.length !== destList.length) {
			throw new InferError(
				`A delta snapshot holds ${snapshot.windows.length} windows and ${snapshot.matrices.length} matrices; the target holds ${target.windows.length} and ${target.matrices.length}.`,
				{ code: 'ARGUMENT' },
			)
		}
		for (let index = 0; index < sourceList.length; index += 1) {
			const src = sourceList[index]
			const dst = destList[index]
			if (src === undefined || dst === undefined || src.length !== dst.length) {
				throw new InferError(
					`Delta snapshot buffer ${index} holds ${src?.length ?? 0} elements; the target buffer holds ${dst?.length ?? 0}.`,
					{ code: 'ARGUMENT' },
				)
			}
		}
	}
	for (const [sourceList, destList] of pairs) {
		for (let index = 0; index < sourceList.length; index += 1) {
			const src = sourceList[index]
			const dst = destList[index]
			if (src === undefined || dst === undefined) continue
			if (src instanceof Float32Array) {
				dst.set(src)
				continue
			}
			const out = new Uint32Array(dst.buffer, dst.byteOffset, dst.length)
			for (let offset = 0; offset < src.length; offset += 1) {
				const bits = src[offset] ?? 0
				const sign = (bits & 0x8000) << 16
				const exponent = (bits >>> 10) & 0x1f
				const fraction = bits & 0x03ff
				if (exponent === 0) {
					if (fraction === 0) {
						out[offset] = sign
					} else {
						const shift = Math.clz32(fraction) - 21
						out[offset] = sign | ((113 - shift) << 23) | (((fraction << shift) & 0x03ff) << 13)
					}
				} else if (exponent === 31) {
					out[offset] = sign | 0x7f80_0000 | (fraction === 0 ? 0 : 0x0040_0000 | (fraction << 13))
				} else {
					out[offset] = sign | ((exponent + 112) << 23) | (fraction << 13)
				}
			}
		}
	}
}

/**
 * Computes the total buffer byte size held by a resting `DeltaSnapshot`.
 *
 * @param snapshot - The resting snapshot to measure
 * @returns Total payload bytes across every stored window and matrix buffer
 *
 * @example
 * ```ts
 * computeDeltaSnapshotBytes({ past: 1, format: 'F16', windows: [new Uint16Array(2)], matrices: [new Uint16Array(4)] }) // 12
 * ```
 */
export function computeDeltaSnapshotBytes(snapshot: DeltaSnapshot): number {
	return [...snapshot.windows, ...snapshot.matrices].reduce(
		(sum, array) => sum + array.byteLength,
		0,
	)
}

/**
 * Computes the normalized positive-excess residual distribution `(p(x) - q(x))_+ / TV(p, q)` used
 * when Doeblin–Thorisson maximal coupling rejects a draft token, returning an empty distribution
 * when `p <= q` everywhere.
 *
 * @param target - The target `TokenDistribution` `p`
 * @param proposal - The proposal `TokenDistribution` `q`
 * @returns The normalized residual `TokenDistribution`
 *
 * @example
 * ```ts
 * computeResidual({ ids: Uint32Array.of(0, 1), probabilities: Float64Array.of(0.5, 0.5) }, { ids: Uint32Array.of(0, 1), probabilities: Float64Array.of(0.8, 0.2) }).ids // Uint32Array [1]
 * ```
 */
export function computeResidual(
	target: TokenDistribution,
	proposal: TokenDistribution,
): TokenDistribution {
	if (
		target.ids.length !== target.probabilities.length ||
		proposal.ids.length !== proposal.probabilities.length
	) {
		throw new InferError('A token distribution needs equal id and probability lengths.', {
			code: 'ARGUMENT',
			context: {
				targetIds: target.ids.length,
				targetProbabilities: target.probabilities.length,
				proposalIds: proposal.ids.length,
				proposalProbabilities: proposal.probabilities.length,
			},
		})
	}
	const proposalMap = new Map<number, number>()
	for (let index = 0; index < proposal.ids.length; index += 1) {
		const id = proposal.ids[index] ?? 0
		proposalMap.set(id, (proposalMap.get(id) ?? 0) + (proposal.probabilities[index] ?? 0))
	}
	const targetMap = new Map<number, number>()
	for (let index = 0; index < target.ids.length; index += 1) {
		const id = target.ids[index] ?? 0
		targetMap.set(id, (targetMap.get(id) ?? 0) + (target.probabilities[index] ?? 0))
	}
	const kept: Array<readonly [id: number, weight: number]> = []
	for (const [id, mass] of targetMap) {
		const excess = mass - (proposalMap.get(id) ?? 0)
		if (excess > 0) kept.push([id, excess])
	}
	const total = kept.reduce((sum, [, weight]) => sum + weight, 0)
	if (total <= 0) {
		return { ids: new Uint32Array(0), probabilities: new Float64Array(0) }
	}
	return {
		ids: Uint32Array.from(kept, ([id]) => id),
		probabilities: Float64Array.from(kept, ([, weight]) => weight / total),
	}
}

/**
 * Executes one Doeblin–Thorisson maximal-coupling step: accepts `proposal.token` with probability
 * `min(1, p(x) / q(x))`, or rejects it and draws from `computeResidual(target, proposal.distribution)`.
 *
 * @param target - The target `TokenDistribution` `p`
 * @param proposal - The drafted token `x` paired with its normalized `TokenDistribution` `q`
 * @param random - Uniform `[0, 1)` PRNG function
 * @returns The sampled token whose exact marginal equals `target`, and whether the proposal was accepted
 *
 * @example
 * ```ts
 * coupleProposal({ ids: Uint32Array.of(0, 1), probabilities: Float64Array.of(0.6, 0.4) }, { token: 0, distribution: { ids: Uint32Array.of(0, 1), probabilities: Float64Array.of(0.5, 0.5) } }, () => 0.1) // [0, true]
 * ```
 */
export function coupleProposal(
	target: TokenDistribution,
	proposal: DraftProposal,
	random: RandomFunction,
): readonly [token: number, accepted: boolean] {
	if (
		target.ids.length === 0 ||
		target.ids.length !== target.probabilities.length ||
		proposal.distribution.ids.length !== proposal.distribution.probabilities.length
	) {
		throw new InferError(
			'Maximal coupling needs non-empty target and balanced token distributions.',
			{
				code: 'ARGUMENT',
				context: {
					targetIds: target.ids.length,
					targetProbabilities: target.probabilities.length,
					proposalIds: proposal.distribution.ids.length,
					proposalProbabilities: proposal.distribution.probabilities.length,
				},
			},
		)
	}
	const targetMass = target.probabilities.reduce(
		(sum, weight, index) => (target.ids[index] === proposal.token ? sum + weight : sum),
		0,
	)
	const proposalMass = proposal.distribution.probabilities.reduce(
		(sum, weight, index) =>
			proposal.distribution.ids[index] === proposal.token ? sum + weight : sum,
		0,
	)
	const acceptDraw = random()
	if (proposalMass > 0 && (targetMass >= proposalMass || acceptDraw * proposalMass < targetMass)) {
		return [proposal.token, true]
	}
	const residual = computeResidual(target, proposal.distribution)
	const pool = residual.ids.length > 0 ? residual : target
	const drawn = computeDraw(pool.probabilities, random())
	const fallback = drawn === -1 ? pool.ids.length - 1 : drawn
	return [pool.ids[fallback] ?? 0, false]
}

/**
 * Computes half the L1 total variation distance between two token distributions.
 *
 * @param left - First `TokenDistribution`
 * @param right - Second `TokenDistribution`
 * @returns Total variation distance in `[0, 1]`
 *
 * @example
 * ```ts
 * computeTotalVariation({ ids: Uint32Array.of(0, 1), probabilities: Float64Array.of(0.8, 0.2) }, { ids: Uint32Array.of(0, 1), probabilities: Float64Array.of(0.5, 0.5) }) // 0.3
 * ```
 */
export function computeTotalVariation(left: TokenDistribution, right: TokenDistribution): number {
	if (
		left.ids.length !== left.probabilities.length ||
		right.ids.length !== right.probabilities.length
	) {
		throw new InferError('A token distribution needs equal id and probability lengths.', {
			code: 'ARGUMENT',
			context: {
				leftIds: left.ids.length,
				leftProbabilities: left.probabilities.length,
				rightIds: right.ids.length,
				rightProbabilities: right.probabilities.length,
			},
		})
	}
	const leftMap = new Map<number, number>()
	for (let index = 0; index < left.ids.length; index += 1) {
		const id = left.ids[index] ?? 0
		leftMap.set(id, (leftMap.get(id) ?? 0) + (left.probabilities[index] ?? 0))
	}
	const rightMap = new Map<number, number>()
	for (let index = 0; index < right.ids.length; index += 1) {
		const id = right.ids[index] ?? 0
		rightMap.set(id, (rightMap.get(id) ?? 0) + (right.probabilities[index] ?? 0))
	}
	const ids = new Set<number>([...leftMap.keys(), ...rightMap.keys()])
	return (
		0.5 *
		Array.from(ids).reduce(
			(sum, id) => sum + Math.abs((leftMap.get(id) ?? 0) - (rightMap.get(id) ?? 0)),
			0,
		)
	)
}

/**
 * Resolves the WGSL shader source and entry point for one `VisionPassDispatch`, applying
 * optional `subgroups` and `f16` shader feature flags.
 *
 * @param dispatch - The vision pass dispatch descriptor
 * @param features - Optional active WebGPU shader features
 * @returns The compiled WGSL source and entry-point name
 *
 * @example
 * ```ts
 * resolveVisionShader({ program: 'gelu', bindings: [], groups: [1, 1, 1], parameters: [0, 64] })[1] // 'main'
 * ```
 */
export function resolveVisionShader(
	dispatch: VisionPassDispatch,
	features?: Partial<ShaderFeatures>,
): readonly [source: string, entry: string] {
	const { program, format, bindings, groups, parameters } = dispatch
	if (program === 'multiply' || program === 'add' || program === 'rotate') {
		return resolvePassShader(
			{
				program,
				...(format === undefined ? {} : { format }),
				bindings,
				groups,
				parameters,
			},
			features,
		)
	}
	return [compilePassShader(VISION_PASS_SOURCES[program], 'main', features), 'main']
}

/**
 * Plans every WebGPU compute pass and device buffer byte size for encoding one image through a
 * `qwen3vl` vision projector, mirroring `Encoder.encode` with GPU-native kernels.
 *
 * @param input - Projector shape, weight layout, configured token limit, patch grid, and device limits
 * @returns Buffer byte sizes and ordered pass sequences (`stem`, `blocks`, `head`)
 *
 * @example
 * ```ts
 * const plan = planVisionPasses({ projector, weights, limit: 16, columns: 4, rows: 4, limits })
 * ```
 */
export function planVisionPasses(input: VisionPassPlanInput): VisionPassPlan {
	const { projector, weights, limit, columns, rows, limits } = input
	const { dimension, heads, width, patch, merge, projection, epsilon } = projector
	const count = columns * rows
	const perToken = merge * merge
	if (
		!matchesCount(limit, 1) ||
		!matchesCount(columns, 1) ||
		!matchesCount(rows, 1) ||
		columns % merge !== 0 ||
		rows % merge !== 0 ||
		count > perToken * limit
	) {
		throw new InferError(
			`A vision pass plan needs a positive merge-aligned grid fitting within limit ${limit}; received ${columns}x${rows}.`,
			{ code: 'ARGUMENT', context: { limit, columns, rows, merge } },
		)
	}
	const head = dimension / heads
	if (!Number.isInteger(head) || head <= 0 || head > 256 || head % 4 !== 0) {
		throw new InferError(
			`A vision pass plan supports positive head width <= 256 divisible by 4; received ${head}.`,
			{ code: 'ARGUMENT', context: { dimension, heads, head } },
		)
	}
	const vision = computeVisionLayout(projector, limit)
	const stateBytes = vision.weights
	const weightBytes = weights.length - vision.weights
	const anglesBytes = Math.max(16, count * head * 4)
	if (stateBytes > limits.buffer || weightBytes > limits.buffer || anglesBytes > limits.buffer) {
		throw new InferError(
			`Vision encoder device buffers (${stateBytes}, ${weightBytes}, ${anglesBytes}) pass maxBufferSize ${limits.buffer}.`,
			{
				code: 'DEVICE',
				context: { stateBytes, weightBytes, anglesBytes, buffer: limits.buffer },
			},
		)
	}
	const [stateBinding] = buildPassBinding(0, 0, stateBytes, limits)
	const [anglesBinding] = buildPassBinding(2, 0, anglesBytes, limits)
	const { patches, residual, normed, projected, attended, up, merged, output } = vision
	const patchSpan = 3 * patch * patch
	const tokens = count / perToken
	const hidden = perToken * dimension

	const [patchFirst, patchSecond] = weights.patch
	if (patchFirst === undefined || patchSecond === undefined) {
		throw new InferError('A vision pass plan requires two patch convolution kernels.', {
			code: 'ARGUMENT',
			context: { kernels: weights.patch.length },
		})
	}
	const multiplySpecs: ReadonlyArray<
		readonly [MatrixLayout, number, number, number, number, number]
	> = [
		[patchFirst, patchSpan, patches, residual, dimension, count],
		[patchSecond, patchSpan, patches, normed, dimension, count],
		...weights.blocks.flatMap(
			(block): ReadonlyArray<readonly [MatrixLayout, number, number, number, number, number]> => [
				[block.projection.matrix, dimension, normed, projected, 3 * dimension, count],
				[block.output.matrix, dimension, attended, normed, dimension, count],
				[block.up.matrix, dimension, normed, up, width, count],
				[block.down.matrix, width, up, normed, dimension, count],
			],
		),
		[weights.hidden.matrix, hidden, normed, merged, hidden, tokens],
		[weights.output.matrix, hidden, merged, output, projection, tokens],
	]
	const multiplies = multiplySpecs.map(
		([
			run,
			columnsWidth,
			sourceOffset,
			destOffset,
			stride,
			rowCount,
		]): readonly VisionPassDispatch[] =>
			buildMultiplyPasses(
				limits,
				stateBinding,
				{ ...run, offset: run.offset - vision.weights },
				{
					columns: columnsWidth,
					count: rowCount,
					source: sourceOffset,
					destination: { offset: destOffset, stride },
					buffer: 1,
				},
			).map((pass) => ({
				program: 'multiply',
				...(pass.format === undefined ? {} : { format: pass.format }),
				bindings: pass.bindings,
				groups: pass.groups,
				parameters: pass.parameters,
			})),
	)

	const biasSpecs: ReadonlyArray<readonly [number, number, number, number]> = [
		[weights.bias, residual, dimension, count],
		...weights.blocks.flatMap((block): ReadonlyArray<readonly [number, number, number, number]> => [
			[block.projection.bias, projected, 3 * dimension, count],
			[block.output.bias, normed, dimension, count],
			[block.up.bias, up, width, count],
			[block.down.bias, normed, dimension, count],
		]),
		[weights.hidden.bias, merged, hidden, tokens],
		[weights.output.bias, output, projection, tokens],
	]
	const biases = biasSpecs.map(
		([biasOffset, targetOffset, rowWidth, rowCount]): VisionPassDispatch => {
			const [biasBinding, byteDelta] = buildPassBinding(
				1,
				biasOffset - vision.weights,
				biasOffset - vision.weights + 4 * rowWidth,
				limits,
			)
			return {
				program: 'bias',
				bindings: [stateBinding, biasBinding],
				groups: computePassGroups(Math.ceil((rowCount * rowWidth) / PASS_WORKGROUP), limits),
				parameters: [targetOffset, byteDelta / 4, rowWidth, rowCount],
			}
		},
	)

	const normSpecs: readonly NormLayout[] = [
		...weights.blocks.flatMap((block) => [block.attention, block.feedforward]),
		weights.norm,
	]
	const norms = normSpecs.map((norm): VisionPassDispatch => {
		const [gainBinding, gainDelta] = buildPassBinding(
			1,
			norm.gain - vision.weights,
			norm.gain - vision.weights + 4 * dimension,
			limits,
		)
		const [biasBinding, biasDelta] = buildPassBinding(
			1,
			norm.bias - vision.weights,
			norm.bias - vision.weights + 4 * dimension,
			limits,
		)
		return {
			program: 'layernorm',
			bindings: [stateBinding, gainBinding, biasBinding],
			groups: computePassGroups(count, limits),
			parameters: [
				residual,
				normed,
				gainDelta / 4,
				biasDelta / 4,
				count,
				dimension,
				readFloatBits(epsilon),
			],
		}
	})

	const addGroups = computePassGroups(Math.ceil((count * dimension) / PASS_WORKGROUP), limits)
	const addNormed: VisionPassDispatch = {
		program: 'add',
		bindings: [stateBinding],
		groups: addGroups,
		parameters: [residual, normed, count * dimension],
	}
	const addPositions: VisionPassDispatch = {
		program: 'add',
		bindings: [stateBinding],
		groups: addGroups,
		parameters: [residual, attended, count * dimension],
	}
	const blockCount = weights.blocks.length
	const stem: readonly VisionPassDispatch[] = [
		...(multiplies[0] ?? []),
		...(multiplies[1] ?? []),
		addNormed,
		...(biases[0] === undefined ? [] : [biases[0]]),
		addPositions,
	]
	const blocks = weights.blocks.map((_, layer): readonly VisionPassDispatch[] => {
		const mIdx = 2 + 4 * layer
		const bIdx = 1 + 4 * layer
		const nIdx = 2 * layer
		const attnNorm = norms[nIdx]
		const ffnNorm = norms[nIdx + 1]
		const qkvBias = biases[bIdx]
		const outBias = biases[bIdx + 1]
		const upBias = biases[bIdx + 2]
		const downBias = biases[bIdx + 3]
		return [
			...(attnNorm === undefined ? [] : [attnNorm]),
			...(multiplies[mIdx] ?? []),
			...(qkvBias === undefined ? [] : [qkvBias]),
			{
				program: 'rotate',
				bindings: [stateBinding, anglesBinding],
				groups: computePassGroups(
					Math.ceil((count * 2 * heads * (head / 2)) / PASS_WORKGROUP),
					limits,
				),
				parameters: [projected, 3 * dimension, 2 * heads, head, head / 2, 0, 0, count, 0],
			},
			{
				program: 'attend',
				bindings: [stateBinding],
				groups: computePassGroups(count * heads, limits),
				parameters: [projected, attended, count, heads, head, dimension],
			},
			...(multiplies[mIdx + 1] ?? []),
			...(outBias === undefined ? [] : [outBias]),
			addNormed,
			...(ffnNorm === undefined ? [] : [ffnNorm]),
			...(multiplies[mIdx + 2] ?? []),
			...(upBias === undefined ? [] : [upBias]),
			{
				program: 'gelu',
				bindings: [stateBinding],
				groups: computePassGroups(Math.ceil((count * width) / PASS_WORKGROUP), limits),
				parameters: [up, count * width],
			},
			...(multiplies[mIdx + 3] ?? []),
			...(downBias === undefined ? [] : [downBias]),
			addNormed,
		]
	})
	const tailNorm = norms[2 * blockCount]
	const hiddenMul = multiplies[2 + 4 * blockCount]
	const hiddenBias = biases[1 + 4 * blockCount]
	const outMul = multiplies[3 + 4 * blockCount]
	const outBias = biases[2 + 4 * blockCount]
	const headPasses: readonly VisionPassDispatch[] = [
		...(tailNorm === undefined ? [] : [tailNorm]),
		...(hiddenMul ?? []),
		...(hiddenBias === undefined ? [] : [hiddenBias]),
		{
			program: 'gelu',
			bindings: [stateBinding],
			groups: computePassGroups(Math.ceil((tokens * hidden) / PASS_WORKGROUP), limits),
			parameters: [merged, tokens * hidden],
		},
		...(outMul ?? []),
		...(outBias === undefined ? [] : [outBias]),
	]
	return {
		buffers: [stateBytes, weightBytes, anglesBytes],
		stem,
		blocks,
		head: headPasses,
	}
}
