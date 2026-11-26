import type { AnyFunction } from '@orkestrel/contract'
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
} from '@orkestrel/agent'
import { decodeUTF8, encodeHex } from '@orkestrel/codec'
import type {
	Architecture,
	ArchitectureFamily,
	AttendCommand,
	BackboneOptions,
	BlockCache,
	BlockLayout,
	BlockMixer,
	ChatTemplateExpression,
	ChatTemplateScope,
	ChatTemplateToken,
	ChatTemplateValue,
	CheckFault,
	CheckpointTensor,
	CompletionResult,
	ConvolveCommand,
	DeltaBlock,
	Digest,
	ExecutorContext,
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
	LearnErrorContext,
	LearnProviderOptions,
	MemoryLayout,
	MultiplyCommand,
	RecurCommand,
	SafetensorsTensor,
	SamplerOptions,
	ThreadMessage,
	ThreadSetup,
	TokenizerInterface,
	MatrixLayout,
	WeightFormat,
	WeightLayout,
} from './types.js'
import type { THREAD_OPCODES } from './constants.js'
import {
	admitValue,
	attempt,
	canonicalStringify,
	describeFaults,
	isArray,
	isBoolean,
	isFunction,
	isMap,
	isNonNegativeInteger,
	isNull,
	isNumber,
	isObject,
	isRecord,
	isSharedArrayBuffer,
	isString,
	isUndefined,
	keyOf,
	literalOf,
	parseJSON,
	truncateFaultText,
} from '@orkestrel/contract'
import type { TimeoutInterface } from '@orkestrel/timeout'
import { isTimeoutDuration, MAX_TIMEOUT_MS } from '@orkestrel/timeout'
import {
	ARCHITECTURE_FAMILIES,
	ARCHITECTURE_KEYS,
	BLOCK_TENSORS,
	CONVOLUTION_TAPS,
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
	JINJA_DEPTH_LIMIT,
	JINJA_ESCAPES,
	JINJA_FUNCTIONS,
	JINJA_LITERALS,
	JINJA_LOOP_REFUSALS,
	JINJA_METHODS,
	JINJA_SEGMENT_PATTERN,
	JINJA_SPACE,
	JINJA_TOKEN_PATTERN,
	LLAMA_BLOCK_TENSORS,
	LLAMA_BOOKKEEPING,
	LLAMA_CONTEXT,
	LLAMA_TENSORS,
	LLAMA_THETA,
	MEMORY_PAGE,
	SAFETENSORS_FORMATS,
	SAFETENSORS_HEADER_LIMIT,
	SAFETENSORS_INDEX,
	TOKEN_TYPES,
	END_TOKEN_NAMES,
	UTF8_ENCODER,
	ATTEND_LOCALS,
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
	LEARN_PROVIDER_SAMPLER,
	LITTLE_ENDIAN,
	MEMORY_ALIGNMENT,
	MULTIPLY_LOCALS,
	SAMPLER_SELECTION_LIMIT,
	SEED_LIMIT,
	SHA256_PATTERN,
	THREAD_FAULT_LIMIT,
	THREAD_STATUS_SLOTS,
	THREAD_TIMEOUT,
	WASM_OPCODES,
	WASM_SIMD,
	WASM_TYPES,
	ACTIVATION_FORMATS,
} from './constants.js'
import { headRecordContract } from './contracts.js'
import { isLearnError, LearnError } from './errors.js'
import {
	isAbsent,
	isIntegerList,
	isPositiveInteger,
	isPositiveNumber,
	isSeed,
	isStop,
	isTemperature,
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
 * renderQuoted('blk.0') // '"blk.0"'
 * ```
 */
export function renderQuoted(text: string): string {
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
 * checkFaults([[{ limit: 0 }, false, 'its limit is 0']], (named) => `A run refuses: ${named}.`) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkFaults(
	faults: readonly CheckFault[],
	render: (named: string) => string,
): void {
	const found = faults.filter(([, valid]) => !valid)
	if (found.length === 0) return
	throw new LearnError(render(found.map(([, , fault]) => fault).join('; ')), {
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
 * Builds the learn error a byte source raises for a host failure.
 *
 * @remarks
 * When the signal has aborted by the time the failure is wrapped, it builds an `ABORT` error carrying
 * the signal's reason, whatever the failure, because a host rejects an aborted request with its own
 * error or with the reason itself, which may be a learn error. Otherwise it returns a learn error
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
): LearnError {
	if (signal?.aborted === true) {
		return new LearnError('The read was aborted by its signal.', {
			code: 'ABORT',
			cause: signal.reason,
		})
	}
	if (isLearnError(cause)) return cause
	return new LearnError(message, { code: 'SOURCE', cause })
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
 * checkRead(0, 4, 2) // throws LearnError { code: 'SOURCE' }
 * ```
 */
export function checkRead(offset: number, length: number, size: number): void {
	if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(length) || length < 0) {
		throw new LearnError(
			`A read takes a non-negative integer offset and length; it received offset ${String(offset)} and length ${String(length)}.`,
			{ code: 'ARGUMENT', context: { offset, length } },
		)
	}
	if (offset + length > size) {
		throw new LearnError(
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
 * checkSourceSize(-1, 'A file source') // throws LearnError { code: 'ARGUMENT', context: { size: -1 } }
 * ```
 */
export function checkSourceSize(size: number, subject: string): void {
	if (matchesCount(size, 0)) return
	throw new LearnError(
		`${subject} takes a non-negative integer size; it received ${String(size)}.`,
		{ code: 'ARGUMENT', context: { size } },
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
 * @returns The status and the header quoted through `renderQuoted`, as `"null"` when the response
 * carries none
 *
 * @example
 * ```ts
 * renderRangeResponse(new Response(null, { status: 200 })) // 'status 200 and Content-Range "null"'
 * ```
 */
export function renderRangeResponse(response: Response): string {
	return `status ${response.status} and Content-Range ${renderQuoted(String(response.headers.get('content-range')))}`
}

/**
 * Sends one byte-range request and returns the response, mapping a failure to a learn error.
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
		throw buildSourceError(error, `The request for ${renderQuoted(url)} failed.`, signal)
	}
}

/**
 * Reads a response's whole body, mapping a failure to a learn error.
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
			`The body of ${renderQuoted(response.url)} could not be read.`,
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
 * checkBytes(new DataView(new ArrayBuffer(4)), 0, 8) // throws LearnError { code: 'FORMAT' }
 * ```
 */
export function checkBytes(view: DataView, offset: number, length: number): void {
	if (offset + length <= view.byteLength) return
	throw new LearnError(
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
 * extractTruncation(new LearnError('Truncated.', { code: 'FORMAT', context: { end: 40 } })) // 40
 * ```
 */
export function extractTruncation(error: unknown): number | undefined {
	if (!isLearnError(error) || error.code !== 'FORMAT') return undefined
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
		throw new LearnError(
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
		throw new LearnError(`The GGUF string at byte ${offset} is not well-formed UTF-8.`, {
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
		throw new LearnError(`The GGUF boolean at byte ${offset} holds ${byte}, neither 0 nor 1.`, {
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
		throw new LearnError(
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
		throw new LearnError(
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
		throw new LearnError(`The GGUF header holds the key ${renderQuoted(repeated[0])} twice.`, {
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
		throw new LearnError(
			`The GGUF tensor ${renderQuoted(name)} declares ${rank} dimensions; a tensor has 1 to ${GGUF_DIMENSION_LIMIT}.`,
			{ code: 'FORMAT', context: { offset, name, rank } },
		)
	}
	const start = after + 4
	checkBytes(view, start, rank * 8 + 12)
	const dimensions = Array.from({ length: rank }, (_, index) => {
		const extent = view.getBigUint64(start + index * 8, true)
		if (extent < 1n || extent > BigInt(size)) {
			throw new LearnError(
				`The GGUF tensor ${renderQuoted(name)} declares an extent of ${extent}; an extent is 1 to the file's ${size} bytes.`,
				{ code: 'FORMAT', context: { offset, name, extent: String(extent) } },
			)
		}
		return Number(extent)
	})
	const code = view.getUint32(start + rank * 8, true)
	const format = findGGUFFormat(code)
	if (format === undefined) {
		const named = findGGMLType(code)
		throw new LearnError(
			`The GGUF tensor ${renderQuoted(name)} has format ${named === undefined ? String(code) : `${named} (${code})`}; the runtime reads ${Object.entries(
				GGUF_FORMATS,
			)
				.map(([key, id]) => `${key} (${id})`)
				.join(', ')}.`,
			{ code: 'FORMAT', context: { offset, name, format: code, ggml: named } },
		)
	}
	if (!matchesBlocks(dimensions, format)) {
		throw new LearnError(
			`The GGUF tensor ${renderQuoted(name)} is ${format} with an innermost extent of ${dimensions[0]}; each row holds whole blocks of ${GGUF_BLOCKS[format].elements} elements.`,
			{ code: 'FORMAT', context: { offset, name, format, extent: dimensions[0] } },
		)
	}
	const position = view.getBigUint64(start + rank * 8 + 4, true)
	if (position > BigInt(size)) {
		throw new LearnError(
			`The GGUF tensor ${renderQuoted(name)} starts at data offset ${position}, past the ${size}-byte file.`,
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
		throw new LearnError('The file does not open with the GGUF magic bytes.', {
			code: 'FORMAT',
			context: { offset: 0, magic: view.getUint32(0, true) },
		})
	}
	const version = view.getUint32(4, true)
	if (!GGUF_VERSIONS.some((supported) => supported === version)) {
		throw new LearnError(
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
		throw new LearnError(`The ${GGUF_KEYS.alignment} key does not hold a positive uint32.`, {
			code: 'FORMAT',
			context: { key: GGUF_KEYS.alignment },
		})
	}
	const offset = alignOffset(end, alignment)
	const named = new Set(tensors.map((tensor) => tensor.name))
	if (named.size !== tensors.length) {
		throw new LearnError('The GGUF header names one tensor twice.', { code: 'FORMAT' })
	}
	const defect = tensors.find(
		(tensor) =>
			tensor.offset % alignment !== 0 || offset + tensor.offset + computeTensorBytes(tensor) > size,
	)
	if (defect !== undefined) {
		throw new LearnError(
			`The GGUF tensor ${renderQuoted(defect.name)} spans data bytes ${defect.offset} to ${defect.offset + computeTensorBytes(defect)}; its offset must be a multiple of ${alignment} and its data must end within the ${size - offset} bytes after the header.`,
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
		throw new LearnError(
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
	throw new LearnError(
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
		throw new LearnError(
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
 * checkGGUFNumber('uint8', 256) // throws LearnError { code: 'ARGUMENT' }
 * ```
 */
export function checkGGUFNumber(encoding: GGUFNumberEncoding, value: number): void {
	if (encoding === 'float32' || encoding === 'float64') return
	const [lowest, highest] = GGUF_INTEGER_BOUNDS[encoding]
	if (Number.isInteger(value) && value >= lowest && value <= highest) return
	throw new LearnError(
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
		throw new LearnError(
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
		throw new LearnError('A GGUF file names each tensor once; two tensors share a name.', {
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
		throw new LearnError(
			`The tensor ${renderQuoted(defect.name)} needs 1 to ${GGUF_DIMENSION_LIMIT} positive extents, an innermost extent of whole ${defect.format} blocks of ${GGUF_BLOCKS[defect.format].elements} elements, and an offset that is a multiple of ${alignment} whose data ends within the ${size} data bytes.`,
			{
				code: 'ARGUMENT',
				context: { name: defect.name, dimensions: defect.dimensions, offset: defect.offset },
			},
		)
	}
	const overlap = findTensorOverlap(tensors)
	if (overlap !== undefined) {
		throw new LearnError(
			`The tensor ${renderQuoted(overlap.name)} overlaps the tensor before it.`,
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
		throw new LearnError(`The ${GGUF_KEYS.alignment} key holds a positive uint32 when present.`, {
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
 * Throws a learn error with the `FORMAT` code naming a required metadata key a file lacks.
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
	throw new LearnError(`The file lacks the ${renderQuoted(key)} metadata key.`, {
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
	throw new LearnError(
		`The ${renderQuoted(key)} metadata key holds a ${value.encoding} value; it holds a safe integer.`,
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
	throw new LearnError(
		`The ${renderQuoted(key)} metadata key holds a ${value.encoding} value; it holds a string.`,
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
	throw new LearnError(
		`The ${renderQuoted(key)} metadata key holds a ${value.encoding} value; it holds a bool.`,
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
	throw new LearnError(
		`The ${renderQuoted(key)} metadata key holds a ${value.encoding} value; it holds an array of strings.`,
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
	throw new LearnError(
		`The ${renderQuoted(key)} metadata key holds a ${value.encoding} value; it holds an array of safe integers.`,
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
	throw new LearnError(
		`The ${renderQuoted(key)} metadata key holds a ${value.encoding} value; it holds an array of bools.`,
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
	throw new LearnError(
		`The file's architecture is ${renderQuoted(name)}; the runtime reads ${Object.keys(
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
		throw new LearnError(
			'The qwen35 metadata describes no delta block the runtime reads: each count is positive, the key heads divide the value heads, and the value heads span the inner size, which the feed-forward width holds.',
			{ code: 'FORMAT', context: { ...delta, inner, width } },
		)
	}
	return delta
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
 * blocks refuse as `readDeltaBlock` states, or its flags disagree with the interval.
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
		throw new LearnError(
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
	const architecture: Architecture = { ...shape, delta: readDeltaBlock(metadata, width) }
	const key = renderArchitectureKey(family, 'recurrent')
	const flags = readMetadataBooleans(metadata, key)
	if (flags === undefined) return architecture
	// The file bounds its flags and not its count, so the mixers are built only where the two agree.
	const agrees =
		flags.length === blocks &&
		computeMixers(architecture).every((mixer, layer) => flags[layer] === (mixer === 'delta')) &&
		!flags.slice(layers).includes(true)
	if (!agrees) {
		throw new LearnError(
			`The ${renderQuoted(key)} metadata key disagrees with the ${renderQuoted(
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
				throw new LearnError(
					`The head record key ${renderQuoted(name)} holds a value and further keys below it.`,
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
 * admitHeadRecord({ ...record, color: 'red' }) // throws LearnError { code: 'RECORD' }
 * ```
 */
export function admitHeadRecord(value: unknown): HeadRecord {
	const outcome = admitValue(headRecordContract, value)
	if (!outcome.success) {
		throw new LearnError(
			`The head record fails its contract. ${describeFaults(outcome.error.faults, headRecordContract.schema)}`,
			{ code: 'RECORD', context: { faults: outcome.error.faults } },
		)
	}
	const record = outcome.value
	if (record.calibration.bias.length !== record.labels.length) {
		throw new LearnError(
			`The head record holds ${record.labels.length} labels and ${record.calibration.bias.length} bias values; it holds one bias value per label.`,
			{
				code: 'RECORD',
				context: { labels: record.labels.length, bias: record.calibration.bias.length },
			},
		)
	}
	if (new Set(record.labels).size !== record.labels.length) {
		throw new LearnError('The head record repeats a label; each label names one output.', {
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
		throw new LearnError(`The file carries no ${HEAD_RECORD_PREFIX}* head record.`, {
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
		throw new LearnError(
			`The metric name ${renderQuoted(unnamed[0])} is empty or holds a dot; a metric name is one key segment.`,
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
	throw new LearnError(`The ${subject} text is not a JSON object.`, {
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
	throw new LearnError(
		`The ${subject} member ${renderQuoted(key)} holds ${renderQuoted(String(JSON.stringify(value)))}, which the importer does not read.`,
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
		throw new LearnError(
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
	throw new LearnError(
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
		throw new LearnError('The tokenizer.json model.merges member is not a list.', {
			code: 'FORMAT',
			context: { key: 'merges' },
		})
	}
	return value.map((merge, index) => {
		if (isString(merge) && merge.split(' ').length === 2) return merge
		if (isArray(merge) && merge.length === 2 && merge.every((part) => isString(part))) {
			return merge.join(' ')
		}
		throw new LearnError(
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
			throw new LearnError(
				`The tokenizer.json vocabulary entry ${renderQuoted(token)} has no non-negative integer id.`,
				{ code: 'FORMAT', context: { token } },
			)
		}
		return [id, token, TOKEN_TYPES.normal]
	})
	const extra = added.map((entry, index): readonly [number, string, number] => {
		const path = `tokenizer.json added_tokens[${index}]`
		if (!isRecord(entry)) {
			throw new LearnError(`The ${path} entry is not an object.`, {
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
		throw new LearnError(`The tokenizer.json gives id ${clash[0]} to two different tokens.`, {
			code: 'FORMAT',
			context: { id: clash[0] },
		})
	}
	const entries = Array.from({ length: byId.size }, (_, id) => byId.get(id))
	const gap = entries.findIndex((entry) => entry === undefined)
	if (gap !== -1) {
		throw new LearnError(
			`The tokenizer.json token ids are not dense: id ${gap} is missing below the ${byId.size} ids it holds.`,
			{ code: 'FORMAT', context: { id: gap } },
		)
	}
	const tokens = entries.map((entry) => entry?.[1] ?? '')
	const types = entries.map((entry) => entry?.[2] ?? TOKEN_TYPES.normal)
	if (new Set(tokens).size !== tokens.length) {
		throw new LearnError('The tokenizer.json gives one token two ids.', { code: 'FORMAT' })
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
		throw new LearnError(
			`The safetensors file holds ${bytes.length} bytes, fewer than its 8-byte header length.`,
			{ code: 'FORMAT', context: { size: bytes.length } },
		)
	}
	const length = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getBigUint64(
		0,
		true,
	)
	if (length > BigInt(Math.min(SAFETENSORS_HEADER_LIMIT, bytes.length - 8))) {
		throw new LearnError(
			`The safetensors header declares ${length} bytes, past the file or the ${SAFETENSORS_HEADER_LIMIT}-byte limit.`,
			{ code: 'FORMAT', context: { length: String(length) } },
		)
	}
	const start = 8 + Number(length)
	const text = decodeUTF8(bytes.subarray(8, start))
	if (text === undefined) {
		throw new LearnError('The safetensors header is not well-formed UTF-8.', { code: 'FORMAT' })
	}
	const json = readJSONRecord(text, 'safetensors header')
	const available = bytes.length - start
	const tensors = Object.entries(json)
		.filter(([name]) => name !== '__metadata__')
		.map(([name, entry]) => readSafetensorsEntry(name, entry, available))
	const overlap = findTensorOverlap(tensors)
	if (overlap !== undefined) {
		throw new LearnError(
			`The safetensors entry ${renderQuoted(overlap.name)} overlaps the entry before it.`,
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
	const subject = `safetensors entry ${renderQuoted(name)}`
	if (!isRecord(entry)) {
		throw new LearnError(`The ${subject} is not an object.`, { code: 'FORMAT', context: { name } })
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
		throw new LearnError(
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
			throw new LearnError(
				`The ${SAFETENSORS_INDEX} weight_map maps the tensor ${renderQuoted(name)} to ${renderQuoted(String(JSON.stringify(shard)))}, which is not a shard file name.`,
				{ code: 'FORMAT', context: { subject: SAFETENSORS_INDEX, name } },
			)
		}),
	)
	const named = [...new Set(mapped.values())]
	const absent = named.find((shard) => !shards.has(shard))
	if (absent !== undefined) {
		throw new LearnError(
			`The ${SAFETENSORS_INDEX} names the shard ${renderQuoted(absent)}, which the call does not supply; it supplies ${[...shards.keys()].map((shard) => renderQuoted(shard)).join(', ') || 'none'}.`,
			{ code: 'ARGUMENT', context: { shard: absent } },
		)
	}
	const unnamed = [...shards.keys()].find((shard) => !named.includes(shard))
	if (unnamed !== undefined) {
		throw new LearnError(
			`The call supplies the shard ${renderQuoted(unnamed)}, which the ${SAFETENSORS_INDEX} names for no tensor.`,
			{ code: 'ARGUMENT', context: { shard: unnamed } },
		)
	}
	const stored = named.flatMap((shard) => {
		try {
			return readCheckpoint(shards.get(shard) ?? new Uint8Array(0)).map(
				(tensor) => [shard, tensor] as const,
			)
		} catch (error) {
			if (!isLearnError(error)) throw error
			throw new LearnError(`The shard ${renderQuoted(shard)} is unreadable: ${error.message}`, {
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
		throw new LearnError(
			`The tensor ${renderQuoted(name)} is stored in both the shard ${renderQuoted(shard)} and the shard ${renderQuoted(other)}.`,
			{ code: 'FORMAT', context: { name, shards: [shard, other] } },
		)
	}
	const unlisted = stored.find(([, tensor]) => !mapped.has(tensor.name))
	if (unlisted !== undefined) {
		const [shard, { name }] = unlisted
		throw new LearnError(
			`The shard ${renderQuoted(shard)} holds the tensor ${renderQuoted(name)}, which the ${SAFETENSORS_INDEX} does not list.`,
			{ code: 'FORMAT', context: { name, shard } },
		)
	}
	const misplaced = stored.find(([shard, tensor]) => mapped.get(tensor.name) !== shard)
	if (misplaced !== undefined) {
		const [shard, { name }] = misplaced
		throw new LearnError(
			`The shard ${renderQuoted(shard)} holds the tensor ${renderQuoted(name)}, which the ${SAFETENSORS_INDEX} maps to the shard ${renderQuoted(mapped.get(name) ?? '')}.`,
			{ code: 'FORMAT', context: { name, shard } },
		)
	}
	const missing = [...mapped].find(([name]) => !holders.has(name))
	if (missing !== undefined) {
		const [name, shard] = missing
		throw new LearnError(
			`The ${SAFETENSORS_INDEX} maps the tensor ${renderQuoted(name)} to the shard ${renderQuoted(shard)}, which does not hold it.`,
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
	throw new LearnError(
		`No tensor of the decoder's shape has the GGUF suffix ${renderQuoted(suffix)}.`,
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
		throw new LearnError(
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
		throw new LearnError(
			`The checkpoint lacks the tensor ${renderQuoted(name)}: the num_hidden_layers of ${architecture.layers} in config.json needs at least ${count} tensors, and the checkpoint holds ${kept.length}.`,
			{
				code: 'FORMAT',
				context: { name, layers: architecture.layers, needed: count, tensors: kept.length },
			},
		)
	}
	const needed = 4 * (computeMemoryLength(architecture, 1) + computeWeightLength(architecture))
	if (needed > KERNEL_PAGES * MEMORY_PAGE) {
		throw new LearnError(
			`The config.json model needs ${needed} bytes of WebAssembly memory for a 1-token state; the runtime's 32-bit memory holds ${KERNEL_PAGES * MEMORY_PAGE}.`,
			{ code: 'FORMAT', context: { subject: 'config.json', bytes: needed } },
		)
	}
	const tokens = readMetadataStrings(metadata, GGUF_KEYS.tokens)?.length ?? 0
	if (tokens !== architecture.vocabulary) {
		throw new LearnError(
			`The tokenizer holds ${tokens} tokens and config.json declares a vocab_size of ${architecture.vocabulary}; the importer reads them equal.`,
			{ code: 'FORMAT', context: { tokens, vocabulary: architecture.vocabulary } },
		)
	}
	const stray = [GGUF_KEYS.begin, GGUF_KEYS.end, GGUF_KEYS.turn, GGUF_KEYS.message].find(
		(key) => (readMetadataInteger(metadata, key) ?? 0) >= tokens,
	)
	if (stray !== undefined) {
		throw new LearnError(
			`The special token id ${String(readMetadataInteger(metadata, stray))} for ${renderQuoted(stray)} names no token of the ${tokens}-token vocabulary.`,
			{ code: 'FORMAT', context: { key: stray, tokens } },
		)
	}
	if (readMetadataBoolean(metadata, GGUF_KEYS.prepend) === true && !metadata.has(GGUF_KEYS.begin)) {
		throw new LearnError(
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
		throw new LearnError(`The checkpoint holds two tensors named ${renderQuoted(twice.name)}.`, {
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
		throw new LearnError(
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
		throw new LearnError(
			`The checkpoint holds the tensor ${renderQuoted(unmapped.name)}, which no Llama GGUF tensor maps.`,
			{ code: 'FORMAT', context: { name: unmapped.name } },
		)
	}
	const pairs = plan.map(([source, target, dimensions]) => {
		const tensor = named.get(source)
		if (tensor === undefined) {
			throw new LearnError(
				source === 'lm_head.weight'
					? 'The checkpoint lacks the tensor "lm_head.weight", which config.json needs, since its tie_word_embeddings is false or absent.'
					: `The checkpoint lacks the tensor ${renderQuoted(source)}.`,
				{ code: 'FORMAT', context: { name: source } },
			)
		}
		if (
			!matchesElements(tensor.dimensions, dimensions) ||
			tensor.bytes.length !== computeElements(dimensions) * GGUF_BLOCKS[tensor.format].bytes
		) {
			throw new LearnError(
				`The tensor ${renderQuoted(source)} has extents [${tensor.dimensions.join(', ')}] in ${tensor.bytes.length} ${tensor.format} bytes; config.json implies [${dimensions.join(', ')}].`,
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
			: `the merge ${renderQuoted(broken)}, which is not two tokens joining into a token`,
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
		throw new LearnError(`The tokenizer vocabulary holds ${faults.join('; ')}.`, {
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
 * @example
 * ```ts
 * emitWeight(0).at(-2) // 0x21, the set of the band's lane
 * ```
 */
export function emitWeight(band: number): readonly number[] {
	const { band: first, column, lane } = MULTIPLY_LOCALS
	return [...emitAddress(first + band, column), ...emitLoad(), ...emitSet(lane + band)]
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
 *
 * @example
 * ```ts
 * emitReduction(true, 2, 4)[0] // 0x41, the column's reset
 * ```
 */
export function emitReduction(strict: boolean, height: number, width: number): readonly number[] {
	const { column, limit } = MULTIPLY_LOCALS
	const bands = Array.from({ length: height }, (_, band) => band)
	const groups = Array.from({ length: width }, (_, group) => group)
	const body = [
		...bands.flatMap((band) => emitWeight(band)),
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
 * @example
 * ```ts
 * emitGroups(true, 1, 1)[0] // 0x02, the loop's block
 * ```
 */
export function emitGroups(strict: boolean, height: number, width: number): readonly number[] {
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
			...emitReduction(strict, height, width),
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
 * @example
 * ```ts
 * emitBands(true, 2)[0] // 0x02, the loop's block
 * ```
 */
export function emitBands(strict: boolean, height: number): readonly number[] {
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
			...emitGroups(strict, height, KERNEL_GROUP),
			...emitGroups(strict, height, 1),
			...emitIncrement(row, height),
		],
	)
}

/**
 * Emits the whole body of the kernel's `multiply` function, length-prefixed.
 *
 * @remarks
 * The function computes `output[t * stride + r] = sum over c < columns of weight[r, c] * input[t, c]`
 * for rows `r` in `[start, end)` and every token `t` below `count`, on `F32` weights. Its loops nest
 * tiles of `KERNEL_TILE` tokens outermost, then bands of `KERNEL_BAND` rows, then groups of
 * `KERNEL_GROUP` tokens, then the reduction four columns at a time, so `columns` must be a multiple
 * of 4. A band of one row catches an odd last row, and a group of one token catches a token count
 * that is not a multiple of 4.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 *
 * @example
 * ```ts
 * emitMultiply(true).length > 0 // true
 * ```
 */
export function emitMultiply(strict: boolean): readonly number[] {
	const { columns, pitch, span, limit, tile, count, stop, start, row } = MULTIPLY_LOCALS
	const { i32Shl, i32GeS, i32LtS, select, end } = WASM_OPCODES
	const locals = encodeVector([
		[14, WASM_TYPES.i32],
		[11, WASM_TYPES.v128],
	])
	const prologue = [
		...emitGet(columns),
		...emitConstant(2),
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
			...emitBands(strict, KERNEL_BAND),
			...emitBands(strict, 1),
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
 * `buildGateArguments` resolve every argument but the share. `multiply` reads `F32` weights.
 * `multiplyQ5_0`, `multiplyQ8_0`, `multiplyQ4_K`, and `multiplyQ6_K` take `multiply`'s parameters
 * and read weights stored as the blocks of the format their name ends with, against activation rows
 * that `quantizeQ8_0(input, output, columns, count)` or `quantizeQ8_K` wrote, as `ACTIVATION_FORMATS`
 * pairs them. `convolve(rows, window, taps, count, channels, stride, start, end)` and `recur(rows,
 * matrix, output, count, keys, values, head, stride, spacing, start, end)` run a share of a delta
 * block's channels and of its value heads over `buildConvolveArguments`' and `buildRecurArguments`'
 * values, to the bits of `convolveRows` and `recurRows`. The block multiplies, the quantizers, the
 * convolution, and the delta rule hold no relaxed instruction in either build, and the delta rule
 * is one body in both. The strict build uses no relaxed operation and exports its own arithmetic
 * `exponentiate`, which matches `exponentiate` bit for bit, and its `gate` and `convolve` call it.
 * The fast build's `multiply` uses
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
export function buildKernel(strict: boolean, shared: boolean): Uint8Array<ArrayBuffer> {
	const { i32, f64, function: form } = WASM_TYPES
	const types = encodeVector([
		[form, ...encodeVector(Array.from({ length: 9 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 13 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector([[f64]]), ...encodeVector([[f64]])],
		[form, ...encodeVector(Array.from({ length: 5 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 4 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 8 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 11 }, () => [i32])), ...encodeVector([])],
	])
	const limits = shared
		? [0x03, ...encodeUnsigned(0), ...encodeUnsigned(KERNEL_PAGES)]
		: [0x00, ...encodeUnsigned(0)]
	const memory = [...encodeName('env'), ...encodeName('memory'), 0x02, ...limits]
	const exponential = [...encodeName('env'), ...encodeName('exp'), 0x00, ...encodeUnsigned(2)]
	const blocks: ReadonlyArray<readonly [name: string, type: number, body: readonly number[]]> = [
		[
			'multiplyQ5_0',
			0,
			emitBlockMultiply(GGUF_BLOCKS.Q5_0, computeActivationBytes('Q5_0', 32), emitQ5_0Block),
		],
		[
			'multiplyQ8_0',
			0,
			emitBlockMultiply(GGUF_BLOCKS.Q8_0, computeActivationBytes('Q8_0', 32), emitQ8_0Block),
		],
		[
			'multiplyQ4_K',
			0,
			emitBlockMultiply(GGUF_BLOCKS.Q4_K, computeActivationBytes('Q4_K', 256), emitQ4_KBlock),
		],
		[
			'multiplyQ6_K',
			0,
			emitBlockMultiply(GGUF_BLOCKS.Q6_K, computeActivationBytes('Q6_K', 256), emitQ6_KBlock),
		],
		['quantizeQ8_0', 4, emitQuantize(32, computeActivationBytes('Q8_0', 32), emitQ8_0Quantize())],
		['quantizeQ8_K', 4, emitQuantize(256, computeActivationBytes('Q4_K', 256), emitQ8_KQuantize())],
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
				]
			: [
					['multiply', 0, emitMultiply(false)],
					['attend', 1, emitAttend(false)],
					['gate', 3, emitGate(false)],
					...blocks,
					['convolve', 5, emitConvolve(false)],
					['recur', 6, emitRecur()],
				]
	const first = strict ? 0 : 1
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
		throw new LearnError(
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
 * `topP` passes `isTopP`, and `seed` passes `isSeed`. The error's `context` holds each faulty option
 * under its key, and the message names each one's value, or its type when it is not a number.
 *
 * @param options - The sampler's options
 *
 * @example
 * ```ts
 * checkSamplerOptions({ temperature: -1, seed: 7 }) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkSamplerOptions(options: SamplerOptions): void {
	const { temperature, topK, topP, seed } = options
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
 * checkCount(0, 'A backbone', 'limit') // throws LearnError { code: 'ARGUMENT', context: { limit: 0 } }
 * ```
 */
export function checkCount(value: number, subject: string, name: string): void {
	if (matchesCount(value, 1)) return
	throw new LearnError(`${subject} needs a positive integer ${name}; ${value} is not one.`, {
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
 * writes.
 *
 * @example
 * ```ts
 * checkContext({ ...context, limit: 0 }) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkContext(context: ExecutorContext): void {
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
		throw new LearnError(
			`The executor context needs positive integers; ${invalid.map(([key]) => key).join(', ')} is not one.`,
			{ code: 'ARGUMENT', context: counts },
		)
	}
	if (family === 'llama' && (queries * head !== dimension || delta !== undefined)) {
		throw new LearnError(
			`A llama architecture needs its ${queries} query heads of ${head} to span its dimension of ${dimension}, and no delta blocks.`,
			{ code: 'ARGUMENT', context: { dimension, queries, head, delta } },
		)
	}
	if (queries % groups !== 0) {
		throw new LearnError(
			`The architecture needs its ${groups} key-value heads to divide its ${queries} query heads.`,
			{ code: 'ARGUMENT', context: { queries, groups } },
		)
	}
	if (rotary % 2 !== 0 || rotary > head || (family === 'llama' && rotary !== head)) {
		throw new LearnError(
			`The architecture needs an even rotary width no wider than its head of ${head}, and a llama one exactly as wide; ${rotary} is not one.`,
			{ code: 'ARGUMENT', context: { head, rotary } },
		)
	}
	if (
		delta !== undefined &&
		(delta.values % delta.keys !== 0 || delta.values * delta.head > width)
	) {
		throw new LearnError(
			`The delta blocks need their ${delta.keys} key heads to divide their ${delta.values} value heads, and value heads of ${delta.head} that fit the feed-forward width of ${width}.`,
			{ code: 'ARGUMENT', context: { delta, width } },
		)
	}
	if (delta !== undefined && (delta.taps !== CONVOLUTION_TAPS || delta.head % 4 !== 0)) {
		throw new LearnError(
			`The delta blocks need a convolution of ${CONVOLUTION_TAPS} taps and heads whose width is a multiple of 4; ${delta.taps} taps of heads of ${delta.head} is not one.`,
			{ code: 'ARGUMENT', context: { taps: delta.taps, head: delta.head } },
		)
	}
	if (module !== undefined && head % 4 !== 0) {
		throw new LearnError(
			`The SIMD kernel steps four lanes at a time; a head width of ${head} is not a multiple of 4.`,
			{ code: 'ARGUMENT', context: { head } },
		)
	}
	const needed =
		(computeActivationOffset(architecture, limit) +
			limit * (computeProjectedWidth(architecture) + queries * head)) *
		4
	if (memory.buffer.byteLength < needed) {
		throw new LearnError(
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
 * checkBackboneOptions({ ...options, digest: 'abc' }) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkBackboneOptions(options: BackboneOptions): void {
	const { context, executor, digest, tied } = options
	checkContext(context)
	const { architecture, limit, memory } = context
	const bytes = memory.buffer.byteLength
	const needed = 4 * computeMemoryLength(architecture, limit)
	checkFaults(
		[
			[
				{ digest },
				isString(digest) && SHA256_PATTERN.test(digest),
				`digest is ${isString(digest) ? renderQuoted(digest) : `of type ${typeof digest}`}, not 64 lowercase hexadecimal characters`,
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
 * checkShare(2, 1, 4) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkShare(start: number, end: number, total: number): void {
	if (!matchesCount(start, 0) || !matchesCount(end, start) || end > total) {
		throw new LearnError(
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
 * checkSignal(AbortSignal.abort(), 'The start') // throws a LearnError with the ABORT code
 * ```
 */
export function checkSignal(signal: AbortSignal | undefined, subject: string): void {
	if (signal?.aborted === true) {
		throw new LearnError(`${subject} was aborted.`, { code: 'ABORT', cause: signal.reason })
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
 * checkDestroyed(true, 'The executor') // throws a LearnError with the DESTROYED code
 * ```
 */
export function checkDestroyed(destroyed: boolean, subject: string): void {
	if (destroyed) throw new LearnError(`${subject} has been destroyed.`, { code: 'DESTROYED' })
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
 * checkStart(false, true, 'The thread host') // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkStart(destroyed: boolean, started: boolean, subject: string): void {
	checkDestroyed(destroyed, subject)
	if (started) {
		throw new LearnError(`${subject} has already started; destroy it and create another.`, {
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
 * requireKernel(undefined, false) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function requireKernel<T>(kernel: T | undefined, destroyed: boolean): T {
	checkDestroyed(destroyed, 'The executor')
	if (kernel === undefined) {
		throw new LearnError('The executor has not started; call start with a context first.', {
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
 * a whole number of the format's blocks, and, for `F32` with a compiled module, a multiple of 4.
 * The weight matrix must end within the memory's bytes, the input rows and each of the `count`
 * output rows, `stride` elements apart, within the memory, and the quantized rows within their
 * region. A `BF16` command is refused: its matrices widen to `F32` on load. Every offset is a
 * non-negative number below 2^32, so a byte address at or above 2^31 compares unsigned here, and the
 * kernel reads it unsigned.
 *
 * @example
 * ```ts
 * buildMultiplyArguments(context, { weight: 0, format: 'F32', rows: 2, columns: 4, input: 0, output: 4, stride: 2, count: 1 })
 * ```
 */
export function buildMultiplyArguments(
	context: ExecutorContext,
	command: MultiplyCommand,
): readonly [number, number, number, number, number, number, number] {
	const { weight, format, rows, columns, input, output, stride, count } = command
	const { architecture, limit, memory, module } = context
	if (
		![rows, columns, count].every((size) => matchesCount(size, 1)) ||
		![weight, input, output].every((offset) => matchesCount(offset, 0)) ||
		!matchesCount(stride, rows)
	) {
		throw new LearnError(
			'A multiply needs positive integer rows, columns, and count, non-negative integer offsets, and an integer stride of at least its rows.',
			{ code: 'ARGUMENT', context: { weight, rows, columns, input, output, stride, count } },
		)
	}
	// TODO: [BF16 resident] Run the multiplyBF16 opcode once item 4 keeps BF16 matrices resident.
	if (!Object.hasOwn(ACTIVATION_FORMATS, format) || format === 'BF16') {
		throw new LearnError(
			`A multiply reads F32, Q5_0, Q8_0, Q4_K, or Q6_K weights; ${renderQuoted(String(format))} is not one, and a BF16 matrix widens to F32 on load.`,
			{ code: 'ARGUMENT', context: { format: String(format) } },
		)
	}
	const { elements, bytes } = GGUF_BLOCKS[format]
	if (format === 'F32' && module !== undefined && columns % 4 !== 0) {
		throw new LearnError(
			`The SIMD kernel reduces four columns at a time; ${columns} columns is not a multiple of 4.`,
			{ code: 'ARGUMENT', context: { columns } },
		)
	}
	if (columns % elements !== 0) {
		throw new LearnError(
			`A ${format} row holds whole blocks of ${elements} values; ${columns} columns is not a multiple of ${elements}.`,
			{ code: 'ARGUMENT', context: { format, columns } },
		)
	}
	const layout = computeMemoryLayout(architecture, limit)
	const length = memory.buffer.byteLength
	const quantized = ACTIVATION_FORMATS[format] !== 'F32'
	const reading = quantized ? count * computeActivationBytes(format, columns) : 0
	if (
		weight + (rows * columns * bytes) / elements > length ||
		4 * (layout.activations + input + count * columns) > length ||
		4 * (layout.activations + output + (count - 1) * stride + rows) > length ||
		layout.quantized + reading > layout.weights
	) {
		throw new LearnError(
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
	context: ExecutorContext,
	command: MultiplyCommand,
): readonly [number, number, number, number] {
	const [, quantized] = buildMultiplyArguments(context, command)
	const activations = computeActivationOffset(context.architecture, context.limit)
	return [4 * (activations + command.input), quantized, command.columns, command.count]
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
	const layout = computeMemoryLayout(architecture, limit)
	const cache = layout.blocks[layer]
	if (
		cache?.mixer !== 'attention' ||
		!matchesCount(count, 1) ||
		!matchesCount(past, 0) ||
		past + count > limit
	) {
		throw new LearnError(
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
		throw new LearnError(
			'A gate needs a positive integer width and count, and non-negative integer offsets.',
			{ code: 'ARGUMENT', context: { input, output, width, count } },
		)
	}
	const activations = computeActivationOffset(architecture, limit)
	const length = memory.buffer.byteLength / 4
	if (
		activations + input + 2 * count * width > length ||
		activations + output + count * width > length
	) {
		throw new LearnError(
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
	const layout = computeMemoryLayout(architecture, limit)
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
		throw new LearnError(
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
	const layout = computeMemoryLayout(architecture, limit)
	const cache = layout.blocks[layer]
	const { delta } = architecture
	if (cache?.mixer !== 'delta' || delta === undefined || !matchesCount(count, 1) || count > limit) {
		throw new LearnError(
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
		throw new LearnError(`The kernel module exports no function named ${JSON.stringify(name)}.`, {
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
 * @returns The option when given; otherwise one fewer than the processors, and at least 1
 *
 * @example
 * ```ts
 * resolveThreadSize(undefined, 16) // 15
 * ```
 */
export function resolveThreadSize(size: number | undefined, processors: number): number {
	if (size === undefined) return matchesCount(processors, 2) ? processors - 1 : 1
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
		throw new LearnError(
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
 * quotes the error through `renderQuoted`.
 *
 * @param status - The host's status buffer, as `createThreadStatus` creates it
 *
 * @example
 * ```ts
 * checkThreadFault(status) // throws a LearnError with the THREAD code after a worker failed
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
			: `, raising ${renderQuoted(name === undefined ? message : `${name}: ${message}`)}`
	throw new LearnError(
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
 * unexpected member name with `renderQuoted`, naming at most eight. A value it cannot inspect, such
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
		const named = unexpected.slice(0, 8).map((key) => renderQuoted(key))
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
 * checkThreadProgram({ source: 7 }) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkThreadProgram(program: unknown): void {
	if (isThreadProgram(program)) return
	throw new LearnError(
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
 * checkIsolation(false) // throws a LearnError with the HOST code
 * ```
 */
export function checkIsolation(isolated: boolean): void {
	if (isolated) return
	throw new LearnError(
		'Web Workers can share a memory only on a crossOriginIsolated page: serve the document with Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp.',
		{ code: 'HOST', context: { isolated } },
	)
}

/**
 * Wraps a failure of a thread host's start in a learn error: `ABORT` when the caller aborted, and
 * `THREAD` otherwise, naming the start bound when it passed.
 *
 * @remarks
 * A signal that has aborted by the time the failure is wrapped outranks every failure, a learn error
 * included, so an aborted start rejects with `ABORT` and the caller's reason as its cause, even when
 * that reason is itself a learn error the start's race rejected with. Otherwise a learn error passes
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
): LearnError {
	if (signal?.aborted === true) {
		return new LearnError('The thread start was aborted.', { code: 'ABORT', cause: signal.reason })
	}
	if (isLearnError(error)) return error
	if (timeout !== undefined) {
		return new LearnError(
			`Not every worker thread reported ready within the start bound of ${timeout} ms.`,
			{ code: 'THREAD', context: { timeout }, cause: error },
		)
	}
	return new LearnError('A worker thread failed to start.', { code: 'THREAD', cause: error })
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
 * checkThreadReply({ error: 'LinkError: memory import' }, 2) // throws a LearnError with the THREAD code
 * ```
 */
export function checkThreadReply(reply: unknown, worker: number): void {
	if (matchesReady(reply)) return
	throw new LearnError(`Worker thread ${worker} failed to start: ${renderThreadFault(reply)}`, {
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
export function computeMemoryLayout(architecture: Architecture, limit: number): MemoryLayout {
	const { family, dimension, queries, groups, head, width, vocabulary, delta } = architecture
	const window = delta === undefined ? 0 : (delta.taps - 1) * computeChannels(delta)
	const activations = computeActivationOffset(architecture, limit)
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
		cache: computeCacheOffset(architecture),
		blocks: computeMixers(architecture).map((mixer, layer): BlockCache => {
			const offset = computeBlockOffset(architecture, limit, layer)
			return mixer === 'attention'
				? { mixer, keys: offset, values: offset + limit * groups * head }
				: { mixer, window: offset, matrix: offset + window }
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
 * A two-dimensional tensor keeps its format, except `F16` and `BF16`, which widen to `F32`; a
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
	]
	const entries = placements.map(([name, suffix, fused]) => {
		const tensor = named.get(name)
		if (tensor === undefined) {
			throw new LearnError(`The file lacks the tensor ${renderQuoted(name)}.`, {
				code: 'FORMAT',
				context: { name },
			})
		}
		const dimensions = computeTensorDimensions(suffix, architecture)
		if (!matchesElements(tensor.dimensions, dimensions)) {
			throw new LearnError(
				`The tensor ${renderQuoted(name)} has extents [${tensor.dimensions.join(', ')}]; the runtime reads [${dimensions.join(', ')}].`,
				{ code: 'FORMAT', context: { name, dimensions: tensor.dimensions, expected: dimensions } },
			)
		}
		if (suffix === 'ssm_conv1d.weight' && tensor.format !== 'F32') {
			throw new LearnError(
				`The tensor ${renderQuoted(name)} is stored as ${tensor.format}; the runtime reads a convolution's taps as F32.`,
				{ code: 'FORMAT', context: { name, format: tensor.format } },
			)
		}
		const columns = dimensions[0] ?? 1
		const rows = dimensions[1] ?? 1
		const format: WeightFormat =
			dimensions.length === 1 || tensor.format === 'F16' || tensor.format === 'BF16'
				? 'F32'
				: tensor.format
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
	return {
		embedding: matrices.get('embedding')?.[0] ?? empty,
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
		throw new LearnError(`The file lacks the tensor ${renderQuoted(name)}.`, {
			code: 'FORMAT',
			context: { name },
		})
	}
	if (!matchesElements(tensor.dimensions, dimensions)) {
		throw new LearnError(
			`The tensor ${renderQuoted(name)} has extents [${tensor.dimensions.join(', ')}]; the runtime reads [${dimensions.join(', ')}].`,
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
 * is copied as its stored bytes, unrepacked; an `F16` or `BF16` tensor, and every one-dimensional
 * tensor, is widened to 32-bit floats. An untied output projection is not read. The layout must come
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
		]
	for (const [names, runs] of groups) {
		const members = names.map((name) => {
			const tensor = named.get(name)
			if (tensor === undefined) {
				throw new LearnError(`The file lacks the tensor ${renderQuoted(name)}.`, {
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
 * A forward reads 1 to `limit` tokens, each a safe integer from 0 to below
 * `architecture.vocabulary`, and the depth is an integer from 1 to `architecture.layers`. A
 * `predict` checks its sequence at the depth `architecture.layers`, because it runs every block.
 *
 * @param tokens - The forward's token ids
 * @param depth - The number of decoder blocks to run
 * @param architecture - The decoder's shape
 * @param limit - The most tokens one forward admits
 *
 * @example
 * ```ts
 * checkForward([1, 2], 31, smollm, 128) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkForward(
	tokens: readonly number[],
	depth: number,
	architecture: Architecture,
	limit: number,
): void {
	if (tokens.length === 0 || tokens.length > limit) {
		throw new LearnError(`A forward reads 1 to ${limit} tokens; this one holds ${tokens.length}.`, {
			code: 'ARGUMENT',
			context: { tokens: tokens.length, limit },
		})
	}
	const outside = tokens.findIndex((token) =>
		matchesOutOfVocabulary(token, architecture.vocabulary),
	)
	if (outside >= 0) {
		throw new LearnError(
			`Token ${outside} of the forward is no id of the ${architecture.vocabulary}-token vocabulary.`,
			{ code: 'ARGUMENT', context: { index: outside } },
		)
	}
	if (!matchesCount(depth, 1) || depth > architecture.layers) {
		throw new LearnError(
			`A depth runs 1 to ${architecture.layers} decoder blocks; ${depth} is not one of them.`,
			{ code: 'ARGUMENT', context: { depth, layers: architecture.layers } },
		)
	}
}

/**
 * Computes the number of leading tokens two token sequences share.
 *
 * @remarks
 * A backbone of attention blocks alone reads it against the token list its cache holds: a `predict`
 * reuses that many cached positions, short of its last token, and an `embed` keeps that many. A
 * backbone with delta blocks reads it to test whether a sequence extends the cached list.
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
export function computeSharedPrefix(one: readonly number[], two: readonly number[]): number {
	const index = one.findIndex((token, position) => token !== two[position])
	return index < 0 ? Math.min(one.length, two.length) : index
}

/**
 * Refuses a generation the backbone cannot run, with the `ARGUMENT` code, naming every fault in one
 * refusal.
 *
 * @remarks
 * A generation reads a prompt of 1 to `limit` − 1 tokens, so one drawn token fits within `limit`,
 * each a safe integer from 0 to below `architecture.vocabulary`, and an `options.limit` that is
 * absent or a positive integer. The error's `context` holds `tokens`, the prompt's length, when that
 * length is out of range; `index`, the first position that holds no id; and `limit`, the option's
 * value, when it is faulty.
 *
 * @param tokens - The prompt's token ids
 * @param options - The generation's options
 * @param architecture - The decoder's shape
 * @param limit - The backbone's limit, the most tokens one sequence holds
 *
 * @example
 * ```ts
 * checkGeneration([], { limit: 0 }, smollm, 128) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkGeneration(
	tokens: readonly number[],
	options: GenerationOptions,
	architecture: Architecture,
	limit: number,
): void {
	const index = tokens.findIndex((token) => matchesOutOfVocabulary(token, architecture.vocabulary))
	checkFaults(
		[
			[
				{ tokens: tokens.length },
				tokens.length > 0 && tokens.length < limit,
				`its prompt holds ${tokens.length} tokens, not 1 to ${limit - 1}`,
			],
			[
				{ index },
				index < 0,
				`token ${index} of its prompt is no id of the ${architecture.vocabulary}-token vocabulary`,
			],
			buildLimitFault(options.limit),
		],
		(named) => `A generation refuses its input: ${named}.`,
	)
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
		throw new LearnError(
			`A stop string holds at least one character and is well-formed UTF-16; stop ${fault}, ${renderQuoted(stops[fault] ?? '')}, is not.`,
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
 * Computes the SHA-256 digest of bytes through `crypto.subtle`, as lowercase hexadecimal.
 *
 * @remarks
 * Rejects with the `HOST` code where the host exposes no `crypto.subtle`, such as a page served
 * outside a secure context.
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
	if (typeof crypto !== 'object' || typeof crypto.subtle !== 'object') {
		throw new LearnError(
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
		throw new LearnError('The question holds a value JSON cannot carry.', { code: 'ARGUMENT' })
	}
	return text
}

/**
 * Computes a judge question's signature: the SHA-256 digest of its canonical content's UTF-8 bytes.
 *
 * @remarks
 * A head file's record carries the signature of the question it answers, and a learn judge binds a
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
 * checkHeadWeights({ ...weights, scale: Float32Array.of(0, 1) }, 2) // throws a LearnError with the ARGUMENT code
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
		throw new LearnError(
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
		throw new LearnError(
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
 * Normalizes a chat template's source as Jinja's lexer does before it reads a token: each line
 * break becomes `\n`, and one line break that ends the source is dropped.
 *
 * @remarks
 * `\r\n`, `\r`, and `\n` each count as one line break. Hugging Face's environment leaves Jinja's
 * `keep_trailing_newline` setting off, so one final line break is dropped.
 *
 * @param source - The template's Jinja source
 * @returns The source the scanner reads
 *
 * @example
 * ```ts
 * normalizeJinjaSource('Hi\r\n\r\n') // 'Hi\n'
 * ```
 */
export function normalizeJinjaSource(source: string): string {
	const lines = source.split(/\r\n|\r|\n/)
	return (lines.at(-1) === '' ? lines.slice(0, -1) : lines).join('\n')
}

/**
 * Trims a run of template text by the tags on either side of it, as Hugging Face's Jinja
 * environment does with `trim_blocks` and `lstrip_blocks` on.
 *
 * @remarks
 * `closer` is the delimiter that ends the tag before the text, with its marker, or `''` at the start
 * of the source; `opener` is the delimiter that opens the tag after it, with its marker, or `''` at
 * the end. A `-` marker on either side strips every whitespace character on that side, as Python's
 * `str.isspace` reads whitespace. A `%}` or `#}` without a marker drops one line break that follows
 * it (`trim_blocks`). A `{%` or `{#` without a marker drops the spaces and tabs that open its line,
 * when only whitespace stands between the line's start and the tag (`lstrip_blocks`). A `+` marker
 * turns either setting off for its tag, and a `{{ }}` tag takes neither.
 *
 * @param text - The text between the two tags
 * @param closer - The closing delimiter of the tag before the text
 * @param opener - The opening delimiter of the tag after the text
 * @returns The text the template writes
 *
 * @example
 * ```ts
 * trimJinjaText('\n  ', '%}', '{%') // ''
 * trimJinjaText('Hi \n', '}}', '{{-') // 'Hi'
 * ```
 */
export function trimJinjaText(text: string, closer: string, opener: string): string {
	const kept = closer.startsWith('-')
		? text.replace(new RegExp(`^${JINJA_SPACE}+`, 'u'), '')
		: (closer === '%}' || closer === '#}') && text.startsWith('\n')
			? text.slice(1)
			: text
	if (opener.endsWith('-')) return kept.replace(new RegExp(`${JINJA_SPACE}+$`, 'u'), '')
	if (opener !== '{%' && opener !== '{#') return kept
	const start = kept.lastIndexOf('\n') + 1
	const starting = closer === '' || text.slice(0, text.length - kept.length).endsWith('\n')
	return (start > 0 || starting) && new RegExp(`^${JINJA_SPACE}+$`, 'u').test(kept.slice(start))
		? kept.slice(0, start)
		: kept
}

/**
 * Locates an offset of a chat template's source by its line and column, each counted from 1.
 *
 * @param starts - The offset each line starts at, in order, the first being 0
 * @param offset - The offset to locate
 * @returns The line and the column, in UTF-16 code units
 *
 * @example
 * ```ts
 * locateJinjaOffset([0, 4], 5) // [2, 2]
 * ```
 */
export function locateJinjaOffset(
	starts: readonly number[],
	offset: number,
): readonly [line: number, column: number] {
	const line = Math.max(
		0,
		starts.findLastIndex((start) => start <= offset),
	)
	return [line + 1, offset - (starts[line] ?? 0) + 1]
}

/**
 * Scans the inside of one chat-template tag into its tokens, as Jinja's lexer reads a tag.
 *
 * @remarks
 * Whitespace separates tokens and leaves none. A character no Jinja rule reads becomes a `fault`
 * token, which the compiler reports when it reaches it.
 *
 * @param text - The tag's inside, between its delimiters
 * @param offset - The offset of the inside's first character in the source
 * @param starts - The offset each line of the source starts at, in order
 * @returns The tag's tokens, in order
 *
 * @example
 * ```ts
 * scanJinjaTag(' loop.first ', 2, [0]).map((token) => token.text) // ['loop', '.', 'first']
 * ```
 */
export function scanJinjaTag(
	text: string,
	offset: number,
	starts: readonly number[],
): readonly ChatTemplateToken[] {
	return Array.from(text.matchAll(JINJA_TOKEN_PATTERN)).flatMap(
		(match): readonly ChatTemplateToken[] => {
			const [line, column] = locateJinjaOffset(starts, offset + match.index)
			if (match[1] !== undefined) return []
			if (match[7] !== undefined) {
				return [
					{
						token: 'fault',
						text: `holds the character ${renderQuoted(match[0])}, which starts no token`,
						line,
						column,
					},
				]
			}
			const token =
				match[2] !== undefined
					? 'float'
					: match[3] !== undefined
						? 'integer'
						: match[4] !== undefined
							? 'name'
							: match[5] !== undefined
								? 'string'
								: 'operator'
			return [{ token, text: match[0], line, column }]
		},
	)
}

/**
 * Scans a chat template's normalized source into the tokens the compiler reads: trimmed text, each
 * tag's delimiters and tokens, and a closing `end` token.
 *
 * @remarks
 * Read the source through `normalizeJinjaSource` first. Each run of text is trimmed by
 * `trimJinjaText`, and a run the trims empty leaves no token. A comment leaves no token beyond the
 * trims it applies. A tag that never closes becomes a `fault` token, and nothing after it is read.
 *
 * @param source - The normalized source
 * @returns The tokens, in order, the last one `end`
 *
 * @example
 * ```ts
 * scanJinjaTokens('Hi {{ name }}').map((token) => token.token)
 * // ['text', 'variable', 'name', 'close', 'end']
 * ```
 */
export function scanJinjaTokens(source: string): readonly ChatTemplateToken[] {
	const starts = [0, ...Array.from(source.matchAll(/\n/g), (match) => match.index + 1)]
	const segments = Array.from(source.matchAll(JINJA_SEGMENT_PATTERN))
	const tokens = segments.flatMap((segment, index): readonly ChatTemplateToken[] => {
		const previous = segments[index - 1]
		const text = segment[1] ?? ''
		const opener = segment[2] ?? segment[5] ?? segment[8] ?? segment[11] ?? ''
		const kept = trimJinjaText(text, previous?.[4] ?? previous?.[7] ?? previous?.[10] ?? '', opener)
		const [line, column] = locateJinjaOffset(starts, segment.index)
		const leading: readonly ChatTemplateToken[] =
			kept === '' ? [] : [{ token: 'text', text: kept, line, column }]
		const tag = segment.index + text.length
		const [tagLine, tagColumn] = locateJinjaOffset(starts, tag)
		if (segment[11] !== undefined) {
			const subject = segment[11] === '{#' ? 'comment' : 'tag'
			return [
				...leading,
				{
					token: 'fault',
					text: `opens a ${subject} that never closes`,
					line: tagLine,
					column: tagColumn,
				},
			]
		}
		const inside = segment[3] ?? segment[6]
		const closer = segment[4] ?? segment[7]
		if (inside === undefined || closer === undefined) return leading
		const [closeLine, closeColumn] = locateJinjaOffset(starts, tag + opener.length + inside.length)
		return [
			...leading,
			{
				token: segment[2] === undefined ? 'variable' : 'block',
				text: opener,
				line: tagLine,
				column: tagColumn,
			},
			...scanJinjaTag(inside, tag + opener.length, starts),
			{ token: 'close', text: closer, line: closeLine, column: closeColumn },
		]
	})
	const [line, column] = locateJinjaOffset(starts, source.length)
	return [...tokens, { token: 'end', text: '', line, column }]
}

/**
 * Builds the learn error a chat template's compile raises, located at a token.
 *
 * @remarks
 * The error carries the `FORMAT` code, and its context holds the given members beside the token's
 * `line` and `column`. A refusal of a feature outside the subset names the feature in
 * `context.feature`.
 *
 * @param token - The token the refusal locates
 * @param message - The clause that states what the template does, after "the chat template"
 * @param context - The members the error's context holds beside the position
 * @returns The error to throw
 *
 * @example
 * ```ts
 * buildJinjaError(token, 'uses the filter "tojson"', { feature: 'tojson' }).context?.feature // 'tojson'
 * ```
 */
export function buildJinjaError(
	token: ChatTemplateToken,
	message: string,
	context?: LearnErrorContext,
): LearnError {
	return new LearnError(
		`At line ${token.line}, column ${token.column}, the chat template ${message}.`,
		{ code: 'FORMAT', context: { ...context, line: token.line, column: token.column } },
	)
}

/**
 * Builds the learn error a chat template's render raises when the template refuses a conversation
 * or computes what the subset does not admit.
 *
 * @param message - The clause that states what the template does, after "the chat template"
 * @param context - The members the error's context holds
 * @returns The error to throw, with the `ARGUMENT` code
 *
 * @example
 * ```ts
 * buildJinjaRefusal('adds a string to an integer').code // 'ARGUMENT'
 * ```
 */
export function buildJinjaRefusal(message: string, context?: LearnErrorContext): LearnError {
	return new LearnError(
		`The chat template ${message}.`,
		context === undefined ? { code: 'ARGUMENT' } : { code: 'ARGUMENT', context },
	)
}

/**
 * Renders a chat-template token for a diagnostic: the end of the template, template text, or the
 * token's own text, quoted.
 *
 * @param token - The token to name
 * @returns The token's description
 *
 * @example
 * ```ts
 * renderJinjaToken({ token: 'operator', text: ')', line: 1, column: 9 }) // '")"'
 * ```
 */
export function renderJinjaToken(token: ChatTemplateToken): string {
	if (token.token === 'end') return 'the end of the template'
	if (token.token === 'text') return 'template text'
	return renderQuoted(token.text)
}

/**
 * Checks whether a chat-template token has a form, and a text when one is given.
 *
 * @param token - The token to inspect
 * @param form - The form the token must have
 * @param text - The text the token must hold, if any
 * @returns True if the token has the form and, when given, the text; false otherwise
 *
 * @example
 * ```ts
 * matchesJinjaToken({ token: 'name', text: 'in', line: 1, column: 8 }, 'name', 'in') // true
 * ```
 */
export function matchesJinjaToken(
	token: ChatTemplateToken,
	form: ChatTemplateToken['token'],
	text?: string,
): boolean {
	return token.token === form && (text === undefined || token.text === text)
}

/**
 * Reads the token at a position of a chat template's tokens.
 *
 * @remarks
 * A position past the end reads the last token, which `scanJinjaTokens` makes the `end` token.
 * Thrown with the `FORMAT` code, as `buildJinjaError` states, when the token is a `fault`, and with
 * the `ARGUMENT` code when the list holds no token.
 *
 * @param tokens - The template's tokens
 * @param index - The position to read
 * @returns The token
 *
 * @example
 * ```ts
 * readJinjaToken(scanJinjaTokens('{{ x }}'), 1).text // 'x'
 * ```
 */
export function readJinjaToken(
	tokens: readonly ChatTemplateToken[],
	index: number,
): ChatTemplateToken {
	const token = tokens[index] ?? tokens.at(-1)
	if (token === undefined) {
		throw new LearnError('A chat template compiles from at least its end token.', {
			code: 'ARGUMENT',
		})
	}
	if (token.token === 'fault') throw buildJinjaError(token, token.text)
	return token
}

/**
 * Refuses a chat-template token that lacks a form, or a text when one is given, with the `FORMAT`
 * code.
 *
 * @param tokens - The template's tokens
 * @param index - The position of the token to check
 * @param form - The form the token must have
 * @param text - The text the token must hold, if any
 *
 * @example
 * ```ts
 * checkJinjaToken(scanJinjaTokens('{{ x ] }}'), 2, 'close') // throws LearnError { code: 'FORMAT' }
 * ```
 */
export function checkJinjaToken(
	tokens: readonly ChatTemplateToken[],
	index: number,
	form: ChatTemplateToken['token'],
	text?: string,
): void {
	const token = readJinjaToken(tokens, index)
	if (matchesJinjaToken(token, form, text)) return
	const expected =
		form === 'close' ? 'the tag to close' : text === undefined ? `a ${form}` : renderQuoted(text)
	throw buildJinjaError(token, `expects ${expected} and finds ${renderJinjaToken(token)}`)
}

/**
 * Reads the end of a chat-template tag after its expression: an optional colon where Jinja admits
 * one, then the closing delimiter.
 *
 * @remarks
 * Thrown with the `FORMAT` code, naming the `tuple` feature in `context.feature`, when a comma
 * follows the expression, and as `checkJinjaToken` states when the tag does not close.
 *
 * @param tokens - The template's tokens
 * @param index - The position after the tag's expression
 * @param colon - If `true`, admits one colon before the delimiter, as Jinja does after a block's
 * header; if `false`, the delimiter must follow
 * @returns The position after the closing delimiter
 *
 * @example
 * ```ts
 * checkJinjaClose(scanJinjaTokens('{% else: %}'), 2, true) // 4
 * ```
 */
export function checkJinjaClose(
	tokens: readonly ChatTemplateToken[],
	index: number,
	colon: boolean,
): number {
	const token = readJinjaToken(tokens, index)
	if (matchesJinjaToken(token, 'operator', ',')) {
		throw buildJinjaError(token, 'writes a tuple, which the subset does not admit', {
			feature: 'tuple',
		})
	}
	const start = colon && matchesJinjaToken(token, 'operator', ':') ? index + 1 : index
	checkJinjaToken(tokens, start, 'close')
	return start + 1
}

/**
 * Refuses a chat-template nesting deeper than `JINJA_DEPTH_LIMIT`, with the `FORMAT` code and the
 * limit in `context.limit`.
 *
 * @param depth - The level reached below the template's top, or a tree height in levels
 * @param token - The token the refusal locates
 *
 * @example
 * ```ts
 * checkJinjaDepth(65, token) // throws LearnError { code: 'FORMAT' }
 * ```
 */
export function checkJinjaDepth(depth: number, token: ChatTemplateToken): void {
	if (depth <= JINJA_DEPTH_LIMIT) return
	throw buildJinjaError(token, `nests deeper than ${JINJA_DEPTH_LIMIT} levels`, {
		limit: JINJA_DEPTH_LIMIT,
	})
}

/**
 * Refuses a chat-template token that cannot take a value as a `set` or `for` target.
 *
 * @remarks
 * Thrown with the `FORMAT` code when the token is not a name or is one of the `JINJA_LITERALS`, which
 * Jinja refuses too, and naming the feature in `context.feature` when it is one of the
 * `JINJA_FUNCTIONS`.
 *
 * @param token - The target's token
 *
 * @example
 * ```ts
 * checkJinjaTarget({ token: 'name', text: 'none', line: 1, column: 8 }) // throws LearnError { code: 'FORMAT' }
 * ```
 */
export function checkJinjaTarget(token: ChatTemplateToken): void {
	if (token.token !== 'name' || keyOf(JINJA_LITERALS)(token.text)) {
		throw buildJinjaError(token, `assigns to ${renderJinjaToken(token)}, which is not a name`)
	}
	if (JINJA_FUNCTIONS.some((name) => name === token.text)) {
		throw buildJinjaError(
			token,
			`assigns to the function ${renderQuoted(token.text)}, which the subset does not admit`,
			{ feature: token.text },
		)
	}
}

/**
 * Refuses a member read of Jinja's `loop` value that the subset leaves out, with the `FORMAT` code
 * and `loop.` and the member's name in `context.feature`.
 *
 * @param object - The expression the member is read from
 * @param key - The expression of the member's key
 * @param token - The token the refusal locates
 *
 * @example
 * ```ts
 * checkJinjaLoopMember({ expression: 'name', name: 'loop' }, { expression: 'literal', value: 'revindex' }, token)
 * // throws LearnError { code: 'FORMAT' }
 * ```
 */
export function checkJinjaLoopMember(
	object: ChatTemplateExpression,
	key: ChatTemplateExpression,
	token: ChatTemplateToken,
): void {
	if (object.expression !== 'name' || object.name !== 'loop' || key.expression !== 'literal') return
	const name = key.value
	if (!JINJA_LOOP_REFUSALS.some((member) => member === name)) return
	throw buildJinjaError(
		token,
		`reads ${renderQuoted(`loop.${String(name)}`)}, which the subset does not admit`,
		{ feature: `loop.${String(name)}` },
	)
}

/**
 * Decodes a chat template's string literal as Jinja does: through Python's `unicode-escape` codec.
 *
 * @remarks
 * It reads the escapes `\\`, `\'`, `\"`, `\a`, `\b`, `\f`, `\n`, `\r`, `\t`, `\v`, one to three
 * octal digits, `\x` with 2 hexadecimal digits, `\u` with 4, and `\U` with 8, and drops a backslash
 * that ends a line. It keeps any other escape as written. A backslash before a character outside
 * ASCII yields that character's Python `backslashreplace` form, as Jinja's encoding round trip does.
 * Thrown with the `FORMAT` code for a truncated escape or a code point past U+10FFFF, and naming the
 * `named escape` feature in `context.feature` for a `\N{…}` escape.
 *
 * @param token - The `string` token, with its quotes
 * @returns The string's value
 *
 * @example
 * ```ts
 * decodeJinjaString({ token: 'string', text: "'a\\tb'", line: 1, column: 4 }) // 'a\tb'
 * ```
 */
export function decodeJinjaString(token: ChatTemplateToken): string {
	return token.text
		.slice(1, -1)
		.replace(
			/\\(x[\da-fA-F]{2}|u[\da-fA-F]{4}|U[\da-fA-F]{8}|[0-7]{1,3}|N\{[^}]*\}|[^])/gu,
			(escape: string, body: string) => {
				const lead = body[0] ?? ''
				if (body.length > 1 && lead === 'N') {
					throw buildJinjaError(
						token,
						`writes the named escape ${renderQuoted(escape)}, which the subset does not admit`,
						{ feature: 'named escape' },
					)
				}
				if (body.length > 1 && (lead === 'x' || lead === 'u' || lead === 'U')) {
					const point = Number.parseInt(body.slice(1), 16)
					if (point > 0x10ffff) {
						throw buildJinjaError(token, `writes the escape ${renderQuoted(escape)}, past U+10FFFF`)
					}
					return String.fromCodePoint(point)
				}
				if (/^[0-7]/u.test(body)) return String.fromCodePoint(Number.parseInt(body, 8))
				if (body === 'x' || body === 'u' || body === 'U' || body === 'N') {
					throw buildJinjaError(token, `writes the truncated escape ${renderQuoted(escape)}`)
				}
				if (body === '\n') return ''
				if (keyOf(JINJA_ESCAPES)(body)) return JINJA_ESCAPES[body]
				const point = body.codePointAt(0) ?? 0
				if (point < 0x80) return escape
				const hex = point.toString(16)
				return point < 0x100
					? `\\x${hex.padStart(2, '0')}`
					: point < 0x10000
						? `\\u${hex.padStart(4, '0')}`
						: `\\U${hex.padStart(8, '0')}`
			},
		)
}

/**
 * Decodes a chat template's `integer` or `float` token as Jinja does, with its underscores dropped
 * and an integer read in base 2, 8, 10, or 16 by its prefix.
 *
 * @remarks
 * Thrown with the `FORMAT` code, naming the feature in `context.feature`: `big integer` for an
 * integer past `Number.MAX_SAFE_INTEGER`, which JavaScript cannot hold exactly, and `whole float` for
 * a float with a whole value, such as `1.0`, which the compiled tree cannot tell from an integer
 * while Python prints it as `1.0`.
 *
 * @param token - The `integer` or `float` token
 * @returns The number's value
 *
 * @example
 * ```ts
 * decodeJinjaNumber({ token: 'integer', text: '0x1F', line: 1, column: 4 }) // 31
 * ```
 */
export function decodeJinjaNumber(token: ChatTemplateToken): number {
	const value = Number(token.text.replaceAll('_', ''))
	if (token.token === 'integer' && !Number.isSafeInteger(value)) {
		throw buildJinjaError(
			token,
			`writes the integer ${renderQuoted(token.text)}, past the integers JavaScript holds exactly`,
			{ feature: 'big integer' },
		)
	}
	if (token.token === 'float' && Number.isInteger(value)) {
		throw buildJinjaError(
			token,
			`writes the float ${renderQuoted(token.text)}, whose whole value the subset holds as an integer`,
			{ feature: 'whole float' },
		)
	}
	if (Number.isNaN(value)) {
		throw buildJinjaError(token, `expects a number and finds ${renderJinjaToken(token)}`)
	}
	return value
}

/**
 * Renders the Python type a chat-template value stands for, for a diagnostic.
 *
 * @param value - The value to name
 * @returns The type's description
 *
 * @example
 * ```ts
 * renderJinjaType(new Map()) // 'a mapping'
 * ```
 */
export function renderJinjaType(value: ChatTemplateValue): string {
	if (value === undefined) return 'an undefined value'
	if (value === null) return 'none'
	if (typeof value === 'boolean') return 'a boolean'
	if (typeof value === 'number') return Number.isInteger(value) ? 'an integer' : 'a float'
	if (typeof value === 'string') return 'a string'
	if (isArray(value)) return 'a list'
	if (isMap(value)) return 'a mapping'
	return 'a loop'
}

/**
 * Renders a number as Python's `str` does: a whole number as an `int`, and any other as a `float`
 * in its shortest form.
 *
 * @remarks
 * A float takes scientific notation when its decimal exponent is below -4 or at least 16, with a
 * sign and at least two exponent digits, and prints infinity as `inf`.
 *
 * @param value - The number
 * @returns The number's text
 *
 * @example
 * ```ts
 * renderJinjaNumber(0.00001) // '1e-05'
 * ```
 */
export function renderJinjaNumber(value: number): string {
	if (Number.isNaN(value)) return 'nan'
	if (value === Infinity) return 'inf'
	if (value === -Infinity) return '-inf'
	if (Number.isInteger(value)) return String(value)
	const [digits = '', power = '0'] = value.toExponential().split('e')
	const exponent = Number(power)
	if (exponent >= -4 && exponent < 16) return String(value)
	return `${digits}e${exponent < 0 ? '-' : '+'}${String(Math.abs(exponent)).padStart(2, '0')}`
}

/**
 * Renders a chat-template value as Jinja prints it: Python's `str` of the value, with an undefined
 * value as empty text.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code, naming the `repr` feature in `context.feature`, for a list, a
 * mapping, or a loop, which Python prints as its `repr`.
 *
 * @param value - The value to print
 * @returns The value's text
 *
 * @example
 * ```ts
 * renderJinjaValue(null) // 'None'
 * renderJinjaValue(true) // 'True'
 * ```
 */
export function renderJinjaValue(value: ChatTemplateValue): string {
	if (typeof value === 'string') return value
	if (value === undefined) return ''
	if (value === null) return 'None'
	if (typeof value === 'boolean') return value ? 'True' : 'False'
	if (typeof value === 'number') return renderJinjaNumber(value)
	throw buildJinjaRefusal(
		`prints ${renderJinjaType(value)}, which Python prints as its repr and the subset does not`,
		{ feature: 'repr' },
	)
}

/**
 * Checks whether a chat-template value is true, as Python's `bool` reads it.
 *
 * @param value - The value to test
 * @returns True if the value is true; false if it is undefined, none, false, zero, or empty
 *
 * @example
 * ```ts
 * matchesJinjaTruth('') // false
 * matchesJinjaTruth([0]) // true
 * ```
 */
export function matchesJinjaTruth(value: ChatTemplateValue): boolean {
	if (value === undefined || value === null) return false
	if (typeof value === 'boolean') return value
	if (typeof value === 'number') return value !== 0
	if (typeof value === 'string') return value.length > 0
	if (isArray(value)) return value.length > 0
	if (isMap(value)) return value.size > 0
	return value.length > 0
}

/**
 * Checks whether two chat-template values are equal, as Python's `==` reads them.
 *
 * @remarks
 * Numbers and booleans compare by their numeric values, so `true` equals 1. Strings compare by their
 * text, lists item by item, and mappings key by key. An undefined value equals only another, none
 * equals only none, and a loop value equals only itself.
 *
 * @param left - The first value
 * @param right - The second value
 * @returns True if the values are equal; false otherwise
 *
 * @example
 * ```ts
 * matchesJinjaEqual(true, 1) // true
 * matchesJinjaEqual('1', 1) // false
 * ```
 */
export function matchesJinjaEqual(left: ChatTemplateValue, right: ChatTemplateValue): boolean {
	if (
		(typeof left === 'number' || typeof left === 'boolean') &&
		(typeof right === 'number' || typeof right === 'boolean')
	) {
		return Number(left) === Number(right)
	}
	if (isArray(left)) {
		return (
			isArray(right) &&
			left.length === right.length &&
			left.every((item, index) => matchesJinjaEqual(item, right[index]))
		)
	}
	if (isMap(left)) {
		return (
			isMap(right) &&
			left.size === right.size &&
			Array.from(left).every(
				([key, item]) => right.has(key) && matchesJinjaEqual(item, right.get(key)),
			)
		)
	}
	return left === right
}

/**
 * Compares two chat-template values for order, as Python's `<` reads them.
 *
 * @remarks
 * Numbers and booleans compare by their numeric values, and strings by their code points, as Python
 * compares text. Thrown with the `ARGUMENT` code, naming the `ordering` feature in
 * `context.feature`, for any other pair, which Python refuses or the subset leaves out.
 *
 * @param left - The first value
 * @param right - The second value
 * @returns A negative number when `left` sorts first, a positive one when `right` does, and 0 when
 * neither does
 *
 * @example
 * ```ts
 * compareJinjaValues('\u{ffff}', '\u{10000}') < 0 // true: U+FFFF precedes U+10000
 * ```
 */
export function compareJinjaValues(left: ChatTemplateValue, right: ChatTemplateValue): number {
	if (
		(typeof left === 'number' || typeof left === 'boolean') &&
		(typeof right === 'number' || typeof right === 'boolean')
	) {
		return Number(left) < Number(right) ? -1 : Number(left) > Number(right) ? 1 : 0
	}
	if (typeof left === 'string' && typeof right === 'string') {
		const one = Array.from(left, (character) => character.codePointAt(0) ?? 0)
		const two = Array.from(right, (character) => character.codePointAt(0) ?? 0)
		const index = one.findIndex((point, position) => point !== two[position])
		if (index === -1) return one.length - two.length
		return (one[index] ?? 0) - (two[index] ?? -1)
	}
	throw buildJinjaRefusal(
		`orders ${renderJinjaType(left)} against ${renderJinjaType(right)}, which the subset does not admit`,
		{ feature: 'ordering' },
	)
}

/**
 * Checks whether a chat-template value holds another, as Python's `in` reads them.
 *
 * @remarks
 * A string holds a string it contains, by code points. A list holds an item `matchesJinjaEqual`
 * equates with the value. A mapping holds a string key. An undefined value holds nothing, as Jinja
 * iterates it as empty. Thrown with the `ARGUMENT` code, naming the `membership` feature in
 * `context.feature`, for a non-string inside a string, a list or a mapping as a mapping's key, and a
 * container of any other type, which Python refuses or the subset leaves out.
 *
 * @param value - The value to look for
 * @param container - The value to look in
 * @returns True if the container holds the value; false otherwise
 *
 * @example
 * ```ts
 * matchesJinjaMember('tool', 'tool_calls') // true
 * ```
 */
export function matchesJinjaMember(
	value: ChatTemplateValue,
	container: ChatTemplateValue,
): boolean {
	if (container === undefined) return false
	if (typeof container === 'string' && typeof value === 'string') {
		if (value.isWellFormed()) return container.includes(value)
		return `,${Array.from(container, (character) => character.codePointAt(0)).join(',')},`.includes(
			`,${Array.from(value, (character) => character.codePointAt(0)).join(',')},`,
		)
	}
	if (isArray(container)) return container.some((item) => matchesJinjaEqual(value, item))
	if (isMap(container) && !isArray(value) && !isMap(value)) {
		return typeof value === 'string' && container.has(value)
	}
	throw buildJinjaRefusal(
		`looks for ${renderJinjaType(value)} in ${renderJinjaType(container)}, which the subset does not admit`,
		{ feature: 'membership' },
	)
}

/**
 * Adds two chat-template values, as Python's `+` does for the types the subset admits.
 *
 * @remarks
 * Two strings join. Two integers sum to an integer, and a sum with a float is a float. Thrown with the
 * `ARGUMENT` code, naming the feature in `context.feature`: `big integer` for an integer sum past
 * `Number.MAX_SAFE_INTEGER`, `whole float` for a float sum with a whole value, which Python prints
 * as `2.0`, and `addition` for any other pair, which Python refuses or the subset leaves out.
 *
 * @param left - The first value
 * @param right - The second value
 * @returns The sum
 *
 * @example
 * ```ts
 * addJinjaValues('<|im_start|>', 'user') // '<|im_start|>user'
 * ```
 */
export function addJinjaValues(
	left: ChatTemplateValue,
	right: ChatTemplateValue,
): ChatTemplateValue {
	if (typeof left === 'string' && typeof right === 'string') return left + right
	if (typeof left === 'number' && typeof right === 'number') {
		const sum = left + right
		if (Number.isInteger(left) && Number.isInteger(right)) {
			if (Number.isSafeInteger(sum)) return sum
			throw buildJinjaRefusal(`adds integers past the integers JavaScript holds exactly`, {
				feature: 'big integer',
			})
		}
		if (!Number.isInteger(sum)) return sum
		throw buildJinjaRefusal(
			`adds floats to the whole value ${String(sum)}, which Python prints as a float`,
			{
				feature: 'whole float',
			},
		)
	}
	throw buildJinjaRefusal(
		`adds ${renderJinjaType(right)} to ${renderJinjaType(left)}, which the subset does not admit`,
		{ feature: 'addition' },
	)
}

/**
 * Reads a member of a chat-template value, as Hugging Face's sandboxed Jinja reads `object.key` and
 * `object[key]`.
 *
 * @remarks
 * A mapping yields the value under a string key. A list yields the item at an integer key, and a
 * string the code point there, counted from the end when the key is negative; a boolean key reads as
 * 0 or 1. A loop value yields `index`, `index0`, `first`, `last`, and `length`. Every other read
 * yields undefined, as Jinja does for a missing member. Thrown with the `ARGUMENT` code, naming the
 * feature in `context.feature`, for a read the subset refuses: any member of an undefined value
 * (`undefined`), a key that opens with `__` (`private`), a key naming one of the `JINJA_METHODS` of
 * a string, a list, or a mapping (`method`), a string key of a number or a boolean (`attribute`),
 * and a member of a loop in `JINJA_LOOP_REFUSALS` (`loop.` and its name).
 *
 * @param object - The value to read from
 * @param key - The member's key
 * @returns The member's value
 *
 * @example
 * ```ts
 * readJinjaMember(new Map([['role', 'user']]), 'role') // 'user'
 * readJinjaMember([1, 2], 5) // undefined
 * ```
 */
export function readJinjaMember(
	object: ChatTemplateValue,
	key: ChatTemplateValue,
): ChatTemplateValue {
	if (object === undefined) {
		throw buildJinjaRefusal(
			`reads the member ${typeof key === 'string' ? renderQuoted(key) : renderJinjaType(key)} of an undefined value, which Jinja refuses`,
			{ feature: 'undefined' },
		)
	}
	if (typeof key === 'string' && key.startsWith('__')) {
		throw buildJinjaRefusal(`reads the private member ${renderQuoted(key)}`, { feature: 'private' })
	}
	if (object === null) return undefined
	if (typeof object === 'number' || typeof object === 'boolean') {
		if (typeof key !== 'string') return undefined
		throw buildJinjaRefusal(
			`reads the attribute ${renderQuoted(key)} of ${renderJinjaType(object)}`,
			{
				feature: 'attribute',
			},
		)
	}
	const methods =
		typeof object === 'string'
			? JINJA_METHODS.string
			: isArray(object)
				? JINJA_METHODS.list
				: isMap(object)
					? JINJA_METHODS.mapping
					: []
	if (typeof key === 'string' && methods.includes(key)) {
		throw buildJinjaRefusal(
			`reads the method ${renderQuoted(key)} of ${renderJinjaType(object)}, which the subset does not admit`,
			{ feature: 'method' },
		)
	}
	if (isMap(object)) return typeof key === 'string' ? object.get(key) : undefined
	if (typeof object === 'string' || isArray(object)) {
		const index = typeof key === 'boolean' ? Number(key) : key
		if (typeof index !== 'number' || !Number.isInteger(index)) return undefined
		const items = typeof object === 'string' ? Array.from(object) : object
		return items[index < 0 ? items.length + index : index]
	}
	if (typeof key !== 'string') return undefined
	if (JINJA_LOOP_REFUSALS.some((member) => member === key)) {
		throw buildJinjaRefusal(
			`reads ${renderQuoted(`loop.${key}`)}, which the subset does not admit`,
			{
				feature: `loop.${key}`,
			},
		)
	}
	switch (key) {
		case 'index':
			return object.index0 + 1
		case 'index0':
			return object.index0
		case 'first':
			return object.index0 === 0
		case 'last':
			return object.index0 === object.length - 1
		case 'length':
			return object.length
		default:
			return undefined
	}
}

/**
 * Collects the items a chat template's `for` loop iterates over a value, as Python iterates it.
 *
 * @remarks
 * A list yields its items, a string its code points, a mapping its keys in order, and an undefined
 * value nothing. Thrown with the `ARGUMENT` code, naming the `iteration` feature in
 * `context.feature`, for any other value, which Python refuses or the subset leaves out.
 *
 * @param value - The value the loop iterates
 * @returns The items, in order
 *
 * @example
 * ```ts
 * collectJinjaItems(new Map([['role', 'user'], ['content', 'Hi']])) // ['role', 'content']
 * ```
 */
export function collectJinjaItems(value: ChatTemplateValue): readonly ChatTemplateValue[] {
	if (value === undefined) return []
	if (typeof value === 'string') return Array.from(value)
	if (isArray(value)) return value
	if (isMap(value)) return Array.from(value.keys())
	throw buildJinjaRefusal(`iterates ${renderJinjaType(value)}, which the subset does not admit`, {
		feature: 'iteration',
	})
}

/**
 * Applies one of the filters the subset admits to a chat-template value: `trim` or `length`.
 *
 * @remarks
 * `trim` prints the value as `renderJinjaValue` does, then strips the whitespace Python's
 * `str.strip` strips. `length` counts a string's code points, a list's items, or a mapping's keys,
 * and an undefined value's 0. Thrown with the `ARGUMENT` code, naming the feature in
 * `context.feature`, for another filter (its name) and for the `length` of a value Python refuses or
 * the subset leaves out (`length`).
 *
 * @param name - The filter's name
 * @param value - The value it filters
 * @returns The filtered value
 *
 * @example
 * ```ts
 * applyJinjaFilter('trim', '  Hi\n') // 'Hi'
 * applyJinjaFilter('length', 'héllo') // 5
 * ```
 */
export function applyJinjaFilter(name: string, value: ChatTemplateValue): ChatTemplateValue {
	if (name === 'trim') {
		return renderJinjaValue(value).replace(
			new RegExp(`^${JINJA_SPACE}+|${JINJA_SPACE}+$`, 'gu'),
			'',
		)
	}
	if (name !== 'length') {
		throw buildJinjaRefusal(
			`applies the filter ${renderQuoted(name)}, which the subset does not admit`,
			{
				feature: name,
			},
		)
	}
	if (value === undefined) return 0
	if (typeof value === 'string') return Array.from(value).length
	if (isArray(value)) return value.length
	if (isMap(value)) return value.size
	throw buildJinjaRefusal(
		`measures the length of ${renderJinjaType(value)}, which the subset does not admit`,
		{
			feature: 'length',
		},
	)
}

/**
 * Applies one of the tests the subset admits to a chat-template value: `defined`, `none`, or
 * `string`.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code, naming the test in `context.feature`, for another test.
 *
 * @param name - The test's name
 * @param value - The value it tests
 * @returns True if the value passes the test; false otherwise
 *
 * @example
 * ```ts
 * applyJinjaTest('defined', undefined) // false
 * applyJinjaTest('none', null) // true
 * ```
 */
export function applyJinjaTest(name: string, value: ChatTemplateValue): boolean {
	if (name === 'defined') return value !== undefined
	if (name === 'none') return value === null
	if (name === 'string') return typeof value === 'string'
	throw buildJinjaRefusal(
		`applies the test ${renderQuoted(name)}, which the subset does not admit`,
		{
			feature: name,
		},
	)
}

/**
 * Builds the `messages` value a chat template reads from a conversation: one mapping of `role` and
 * `content` per message, in order.
 *
 * @remarks
 * Each message's `role` and `content` are read once. Thrown with the `ARGUMENT` code when the
 * conversation is not an array, and with the message's position in `context.index` when a message
 * is not an object holding a string `role` and a string `content`.
 *
 * @param messages - The conversation
 * @returns The template's `messages` value
 *
 * @example
 * ```ts
 * buildJinjaMessages([{ id: 'm1', role: 'user', content: 'Hi' }])[0] // Map { 'role' => 'user', 'content' => 'Hi' }
 * ```
 */
export function buildJinjaMessages(messages: readonly Message[]): readonly ChatTemplateValue[] {
	const conversation: unknown = messages
	if (!isArray(conversation)) {
		throw new LearnError('A chat template renders an array of messages.', { code: 'ARGUMENT' })
	}
	return conversation.map((message: unknown, index): ChatTemplateValue => {
		const role: unknown = isObject(message) ? Reflect.get(message, 'role') : undefined
		const content: unknown = isObject(message) ? Reflect.get(message, 'content') : undefined
		if (!isString(role) || !isString(content)) {
			throw new LearnError(
				`The message at index ${index} holds no string role and string content for the chat template.`,
				{ code: 'ARGUMENT', context: { index } },
			)
		}
		return new Map<string, ChatTemplateValue>([
			['role', role],
			['content', content],
		])
	})
}

/**
 * Finds the value a chat template's scope binds to a name, searching from the innermost frame out.
 *
 * @param frames - The scope's frames, outermost first
 * @param name - The name to read
 * @returns The bound value, or undefined when no frame binds the name
 *
 * @example
 * ```ts
 * findJinjaName([new Map([['bos_token', '<s>']])], 'bos_token') // '<s>'
 * ```
 */
export function findJinjaName(frames: ChatTemplateScope, name: string): ChatTemplateValue {
	return frames.findLast((frame) => frame.has(name))?.get(name)
}

/**
 * Binds a name in the innermost frame of a chat template's scope, as Jinja's `set` does, and leaves
 * the given frames unchanged.
 *
 * @param frames - The scope's frames, outermost first
 * @param name - The name to bind
 * @param value - The value to bind it to
 * @returns The frames with the innermost one copied and the name bound in it
 *
 * @example
 * ```ts
 * findJinjaName(bindJinjaName([new Map()], 'turn', 2), 'turn') // 2
 * ```
 */
export function bindJinjaName(
	frames: ChatTemplateScope,
	name: string,
	value: ChatTemplateValue,
): ChatTemplateScope {
	const inner = frames.at(-1) ?? new Map<string, ChatTemplateValue>()
	return [...frames.slice(0, -1), new Map([...inner, [name, value]])]
}

/**
 * Resolves the sampler options a learn provider builds each call's sampler from: each key the
 * options set, and the `LEARN_PROVIDER_SAMPLER` value of each other key.
 *
 * @remarks
 * Each key defaults on its own, so a set `seed` keeps the default temperature, top-k, and top-p. An
 * absent `seed` stays absent, so each call's sampler draws its own.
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
		temperature: options.temperature ?? LEARN_PROVIDER_SAMPLER.temperature,
		topK: options.topK ?? LEARN_PROVIDER_SAMPLER.topK,
		topP: options.topP ?? LEARN_PROVIDER_SAMPLER.topP,
		...(options.seed === undefined ? {} : { seed: options.seed }),
	}
}

/**
 * Refuses a learn provider's token cap and stop strings with the `ARGUMENT` code, naming every fault
 * in one refusal.
 *
 * @remarks
 * `limit` is absent or a positive integer. Each stop string holds at least one character and is
 * well-formed UTF-16, as `buildCompletion` admits it. The error's `context` holds `limit`, the
 * option's value, when it is faulty, and `stop`, the index of each faulty stop string. The provider's
 * sampler options are `checkSamplerOptions`'s to refuse.
 *
 * @param options - The provider's token cap and stop strings
 *
 * @example
 * ```ts
 * checkProviderOptions({ limit: 0, stop: [''] }) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkProviderOptions(options: Pick<LearnProviderOptions, 'limit' | 'stop'>): void {
	const stops = options.stop ?? []
	const indices = stops.flatMap((stop, index) => (isStop(stop) ? [] : [index]))
	checkFaults(
		[
			buildLimitFault(options.limit),
			[
				{ stop: indices },
				indices.length === 0,
				`its stop strings ${indices.map((index) => `${index}, ${renderQuoted(stops[index] ?? '')},`).join(' and ')} are not strings of at least one character in well-formed UTF-16`,
			],
		],
		(named) => `A learn provider refuses its options: ${named}.`,
	)
}

/**
 * Encodes a learn provider's rendered prompt with the base file's tokenizer, keeping exactly one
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
 * Refuses a provider request that asks for more than plain text generation, with the `ARGUMENT`
 * code, naming every refused field in one refusal.
 *
 * @remarks
 * A learn provider renders no tool, decodes under no schema, reads no image, replays no tool call,
 * and separates no reasoning. So it refuses a non-empty `tools`, an `options.schema`, an
 * `options.think` of `true`, and every message whose `images` or `calls` holds an entry. An empty
 * list and a `think` of `false` ask for nothing, and pass. The error's `context` holds `tools`, the
 * advertised tool names; `schema` and `think`, each `true`; and `images` and `calls`, the ids of the
 * messages that carry them.
 *
 * @param messages - The conversation
 * @param tools - The tools the request advertises, if any
 * @param options - The request's per-call options, if any
 *
 * @example
 * ```ts
 * checkProviderRequest([{ id: 'm1', role: 'user', content: 'Hi' }], undefined, { think: true }) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkProviderRequest(
	messages: readonly Message[],
	tools?: ProviderRequest['tools'],
	options?: ProviderStreamOptions,
): void {
	const names = (tools ?? []).map((tool) => tool.name)
	const images = messages.flatMap((message) =>
		(message.images?.length ?? 0) > 0 ? [message.id] : [],
	)
	const calls = messages.flatMap((message) =>
		(message.calls?.length ?? 0) > 0 ? [message.id] : [],
	)
	checkFaults(
		[
			[
				{ tools: names },
				names.length === 0,
				`tools advertises ${names.map((name) => renderQuoted(name)).join(', ')}, and learn calls no tool`,
			],
			[
				{ schema: true },
				options?.schema === undefined,
				'options.schema asks for constrained decoding, which learn does not run',
			],
			[
				{ think: true },
				options?.think !== true,
				'options.think is true, and learn separates no reasoning',
			],
			[
				{ images },
				images.length === 0,
				`the messages ${images.map((id) => renderQuoted(id)).join(', ')} carry images, which learn does not read`,
			],
			[
				{ calls },
				calls.length === 0,
				`the messages ${calls.map((id) => renderQuoted(id)).join(', ')} carry tool calls, which learn does not replay`,
			],
		],
		(named) =>
			`A learn provider generates plain text and refuses its request: ${named}. Send it without them.`,
	)
}

/**
 * Computes the token usage of one learn provider call: the prompt's tokens, and the generated tokens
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
