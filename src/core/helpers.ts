import type {
	Architecture,
	ByteSourceInterface,
	GGUFBigIntEncoding,
	GGUFEncoding,
	GGUFFormat,
	GGUFHeader,
	GGUFNumberEncoding,
	GGUFTensor,
	GGUFValue,
	HeadRecord,
} from './types.js'
import {
	admitValue,
	attempt,
	describeFaults,
	isArray,
	isBoolean,
	isNonNegativeInteger,
	isNull,
	isNumber,
	isRecord,
	isString,
	isUndefined,
	keyOf,
	parseJSON,
	truncateFaultText,
} from '@orkestrel/contract'
import {
	GGUF_ALIGNMENT,
	GGUF_BIGINT_BOUNDS,
	GGUF_DIMENSION_LIMIT,
	GGUF_ELEMENT_BYTES,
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
	LLAMA_BLOCK_TENSORS,
	LLAMA_CONTEXT,
	LLAMA_TENSORS,
	LLAMA_THETA,
	SAFETENSORS_HEADER_LIMIT,
	TOKEN_TYPES,
	UTF8_DECODER,
	UTF8_ENCODER,
} from './constants.js'
import { headRecordContract } from './contracts.js'
import { isLearnError, LearnError } from './errors.js'
import { isAbsent, isIntegerList, isPositiveInteger, isPositiveNumber } from './validators.js'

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
 * Throws a learn error with the `ABORT` code when a signal has aborted, carrying its reason as the
 * cause.
 *
 * @param signal - The signal to check; an absent signal never aborts
 *
 * @example
 * ```ts
 * checkAborted(AbortSignal.abort()) // throws LearnError { code: 'ABORT' }
 * ```
 */
export function checkAborted(signal?: AbortSignal): void {
	if (signal?.aborted !== true) return
	throw new LearnError('The read was aborted by its signal.', {
		code: 'ABORT',
		cause: signal.reason,
	})
}

/**
 * Builds the learn error a byte source raises for a host failure.
 *
 * @remarks
 * Returns a learn error unchanged. When the signal has aborted, it builds an `ABORT` error carrying
 * the signal's reason, because a host rejects an aborted request with its own error. Every other
 * failure becomes a `SOURCE` error carrying it as the cause.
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
	if (isLearnError(cause)) return cause
	if (signal?.aborted === true) {
		return new LearnError('The read was aborted by its signal.', {
			code: 'ABORT',
			cause: signal.reason,
		})
	}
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
 * checkRange(0, 4, 2) // throws LearnError { code: 'SOURCE' }
 * ```
 */
export function checkRange(offset: number, length: number, size: number): void {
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
 * @param tensor - The tensor record
 * @returns The element count times the format's element width
 *
 * @example
 * ```ts
 * computeTensorBytes({ name: 'output_norm.weight', dimensions: [576], format: 'BF16', offset: 0 }) // 1152
 * ```
 */
export function computeTensorBytes(tensor: GGUFTensor): number {
	return computeElements(tensor.dimensions) * GGUF_ELEMENT_BYTES[tensor.format]
}

/**
 * Decodes bytes as strict UTF-8.
 *
 * @param bytes - The bytes to decode
 * @returns The text, or undefined when the bytes are not well-formed UTF-8
 *
 * @example
 * ```ts
 * decodeUTF8(new Uint8Array([0xff])) // undefined
 * ```
 */
export function decodeUTF8(bytes: Uint8Array): string | undefined {
	const outcome = attempt(() => UTF8_DECODER.decode(bytes))
	return outcome.success ? outcome.value : undefined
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
 * findGGUFFormat(8) // undefined, Q8_0 is not read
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
 * oversized extent, an unread format, or an offset past the file.
 *
 * @param view - The header bytes
 * @param offset - The byte the record starts at
 * @param size - The file's length in bytes
 * @returns The tensor and the byte after its record
 *
 * @example
 * ```ts
 * readGGUFTensorRecord(view, offset, size)[0].format // 'BF16'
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
		throw new LearnError(
			`The GGUF tensor ${renderQuoted(name)} has format ${code}; the runtime reads F32 (0), F16 (1), and BF16 (30).`,
			{ code: 'FORMAT', context: { offset, name, format: code } },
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
 * `bytes` carries its `end` in the context, which `extractTruncation` reads.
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
 * Widens a tensor's little-endian data of a stored format into 32-bit floats.
 *
 * @remarks
 * A BF16 value is the high half of an f32, so it widens exactly. Thrown with the `ARGUMENT` code
 * when the byte count is not a whole number of elements.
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
	const width = GGUF_ELEMENT_BYTES[format]
	if (bytes.length % width !== 0) {
		throw new LearnError(
			`A ${format} tensor's data is a multiple of ${width} bytes; it received ${bytes.length}.`,
			{ code: 'ARGUMENT', context: { format, bytes: bytes.length } },
		)
	}
	const count = bytes.length / width
	const values = new Float32Array(count)
	if (format === 'BF16') {
		const bits = new Uint32Array(values.buffer)
		for (let index = 0; index < count; index += 1) {
			bits[index] = ((bytes[2 * index] ?? 0) | ((bytes[2 * index + 1] ?? 0) << 8)) << 16
		}
		return values
	}
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	if (format === 'F16') {
		for (let index = 0; index < count; index += 1) {
			values[index] = widenHalf(view.getUint16(2 * index, true))
		}
		return values
	}
	for (let index = 0; index < count; index += 1) {
		values[index] = view.getFloat32(4 * index, true)
	}
	return values
}

/**
 * Reads one tensor of a GGUF file through a byte source and widens it to 32-bit floats.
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
 * concatBytes([Uint8Array.of(1), Uint8Array.of(2, 3)]) // Uint8Array [1, 2, 3]
 * ```
 */
export function concatBytes(parts: readonly Uint8Array[]): Uint8Array<ArrayBuffer> {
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
	return concatBytes([encodeGGUFBigInts('uint64', [BigInt(body.length)]), body])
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
			return concatBytes([code, encodeGGUFString(value.value)])
		case 'bool':
			return concatBytes([code, Uint8Array.of(value.value ? 1 : 0)])
		case 'uint64':
		case 'int64':
			return concatBytes([code, encodeGGUFBigInts(value.encoding, [value.value])])
		case 'array':
			return concatBytes([code, encodeGGUFArray(value)])
		default:
			return concatBytes([code, encodeGGUFNumbers(value.encoding, [value.value])])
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
	const head = concatBytes([
		encodeGGUFNumbers('uint32', [GGUF_ENCODINGS[value.element]]),
		encodeGGUFBigInts('uint64', [BigInt(value.value.length)]),
	])
	switch (value.element) {
		case 'string':
			return concatBytes([head, ...value.value.map((text) => encodeGGUFString(text))])
		case 'bool':
			return concatBytes([head, Uint8Array.from(value.value, (flag) => (flag ? 1 : 0))])
		case 'uint64':
		case 'int64':
			return concatBytes([head, encodeGGUFBigInts(value.element, value.value)])
		default:
			return concatBytes([head, encodeGGUFNumbers(value.element, value.value)])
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
	return concatBytes([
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
 * Checks the tensor records a GGUF file will carry against the data they index.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code when two tensors share a name, a tensor has a dimension count
 * outside 1 to `GGUF_DIMENSION_LIMIT` or an extent that is not a positive safe integer, an offset is
 * not a non-negative multiple of the alignment, a tensor's data ends past the data, or two tensors'
 * data overlap.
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
			!Number.isSafeInteger(tensor.offset) ||
			tensor.offset < 0 ||
			tensor.offset % alignment !== 0 ||
			tensor.offset + computeTensorBytes(tensor) > size,
	)
	if (defect !== undefined) {
		throw new LearnError(
			`The tensor ${renderQuoted(defect.name)} needs 1 to ${GGUF_DIMENSION_LIMIT} positive extents and an offset that is a multiple of ${alignment} whose data ends within the ${size} data bytes.`,
			{
				code: 'ARGUMENT',
				context: { name: defect.name, dimensions: defect.dimensions, offset: defect.offset },
			},
		)
	}
	const ordered = tensors.toSorted((one, two) => one.offset - two.offset)
	const overlap = ordered.find((tensor, index) => {
		const prior = ordered[index - 1]
		return prior !== undefined && prior.offset + computeTensorBytes(prior) > tensor.offset
	})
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
	const header = concatBytes([
		encodeGGUFNumbers('uint32', [GGUF_MAGIC, GGUF_VERSION]),
		encodeGGUFBigInts('uint64', [BigInt(tensors.length), BigInt(metadata.size)]),
		...Array.from(metadata, ([key, value]) =>
			concatBytes([encodeGGUFString(key), encodeGGUFValue(value)]),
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
 * Reads a Llama-style decoder's shape from a base file's `llama.*` metadata.
 *
 * @remarks
 * Base metadata is foreign, so only the keys `Architecture` mirrors are read and checked. `groups`
 * defaults to `queries`, `vocabulary` to the token count of `tokenizer.ggml.tokens`, and `theta` to
 * `LLAMA_THETA`, as llama.cpp reads them. Thrown with the `FORMAT` code when `general.architecture`
 * is not `llama`, a required key is missing or holds another encoding, a count is not positive, or
 * the heads do not divide the width.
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
	const name = requireMetadata(
		readMetadataString(metadata, GGUF_KEYS.architecture),
		GGUF_KEYS.architecture,
	)
	if (name !== 'llama') {
		throw new LearnError(
			`The file's architecture is ${renderQuoted(name)}; the runtime reads "llama".`,
			{ code: 'FORMAT', context: { key: GGUF_KEYS.architecture } },
		)
	}
	const dimension = requireMetadata(
		readMetadataInteger(metadata, GGUF_KEYS.dimension),
		GGUF_KEYS.dimension,
	)
	const layers = requireMetadata(readMetadataInteger(metadata, GGUF_KEYS.layers), GGUF_KEYS.layers)
	const queries = requireMetadata(
		readMetadataInteger(metadata, GGUF_KEYS.queries),
		GGUF_KEYS.queries,
	)
	const groups = readMetadataInteger(metadata, GGUF_KEYS.groups) ?? queries
	const width = requireMetadata(readMetadataInteger(metadata, GGUF_KEYS.width), GGUF_KEYS.width)
	const vocabulary = requireMetadata(
		readMetadataInteger(metadata, GGUF_KEYS.vocabulary) ??
			readMetadataStrings(metadata, GGUF_KEYS.tokens)?.length,
		GGUF_KEYS.vocabulary,
	)
	const theta = readMetadataNumber(metadata, GGUF_KEYS.theta) ?? LLAMA_THETA
	const epsilon = requireMetadata(
		readMetadataNumber(metadata, GGUF_KEYS.epsilon),
		GGUF_KEYS.epsilon,
	)
	const counts = [dimension, layers, queries, groups, width, vocabulary]
	if (
		!counts.every((count) => count > 0) ||
		dimension % queries !== 0 ||
		queries % groups !== 0 ||
		(dimension / queries) % 2 !== 0 ||
		!(theta > 0) ||
		!(epsilon > 0) ||
		!Number.isFinite(theta) ||
		!Number.isFinite(epsilon)
	) {
		throw new LearnError(
			`The llama metadata describes no decoder the runtime reads: each count is positive, the query heads divide the width into an even head size, the key-value heads divide the query heads, and theta and epsilon are positive and finite.`,
			{
				code: 'FORMAT',
				context: { dimension, layers, queries, groups, width, vocabulary, theta, epsilon },
			},
		)
	}
	return { dimension, layers, queries, groups, width, vocabulary, theta, epsilon }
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
		[GGUF_KEYS.context, { encoding: 'uint32', value: context }],
		[GGUF_KEYS.dimension, { encoding: 'uint32', value: dimension }],
		[GGUF_KEYS.layers, { encoding: 'uint32', value: layers }],
		[GGUF_KEYS.width, { encoding: 'uint32', value: width }],
		[GGUF_KEYS.queries, { encoding: 'uint32', value: queries }],
		[GGUF_KEYS.groups, { encoding: 'uint32', value: groups }],
		[GGUF_KEYS.theta, { encoding: 'float32', value: Math.fround(theta) }],
		[GGUF_KEYS.epsilon, { encoding: 'float32', value: Math.fround(epsilon) }],
		[GGUF_KEYS.rotary, { encoding: 'uint32', value: head }],
		[GGUF_KEYS.vocabulary, { encoding: 'uint32', value: vocabulary }],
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
 * Projects a byte-level BPE `tokenizer.json` into the `tokenizer.ggml.*` metadata of a GGUF base
 * file.
 *
 * @remarks
 * The definition is foreign, so only what the projection reads is checked: no normalizer; a
 * pre-tokenizer `readTokenizerPre` reads; no post-processor, or a `ByteLevel` one; a `ByteLevel`
 * decoder; and a `BPE` model with no dropout, unknown token, affixes, or byte fallback. Every token
 * id from 0 up is present once across the vocabulary and the added tokens, and an added token neither
 * strips nor matches single words. A special added token stores as `control` and any other added
 * token as `defined`. `tokenizer.ggml.add_bos_token` stores `false`, since nothing is prepended.
 * Thrown with the `FORMAT` code on the first member it cannot read.
 *
 * @param tokenizer - The `tokenizer.json` text
 * @returns The metadata, in GGUF order
 *
 * @example
 * ```ts
 * tokenizerToMetadata(text).get('tokenizer.ggml.model') // { encoding: 'string', value: 'gpt2' }
 * ```
 */
export function tokenizerToMetadata(tokenizer: string): ReadonlyMap<string, GGUFValue> {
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
	return new Map<string, GGUFValue>([
		[GGUF_KEYS.model, { encoding: 'string', value: 'gpt2' }],
		[GGUF_KEYS.pre, { encoding: 'string', value: pre }],
		[GGUF_KEYS.tokens, { encoding: 'array', element: 'string', value: tokens }],
		[GGUF_KEYS.types, { encoding: 'array', element: 'int32', value: types }],
		[
			GGUF_KEYS.merges,
			{ encoding: 'array', element: 'string', value: readMerges(model['merges']) },
		],
		[GGUF_KEYS.prepend, { encoding: 'bool', value: false }],
	])
}

/**
 * Reads a safetensors file's header into tensor records of the formats the runtime reads.
 *
 * @remarks
 * Each record keeps its safetensors name, lists its extents innermost first as GGUF does, and holds
 * its offset from the start of the data section, which begins at the returned offset. Thrown with
 * the `FORMAT` code for a header length past the file or `SAFETENSORS_HEADER_LIMIT`, a header that
 * is not a UTF-8 JSON object, a dtype other than F32, F16, and BF16, an entry whose offsets fall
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
): readonly [tensors: readonly GGUFTensor[], offset: number] {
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
	const ordered = tensors.toSorted((one, two) => one.offset - two.offset)
	const overlap = ordered.find((tensor, index) => {
		const prior = ordered[index - 1]
		return prior !== undefined && prior.offset + computeTensorBytes(prior) > tensor.offset
	})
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
 * Thrown with the `FORMAT` code as `readSafetensors` states.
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
export function readSafetensorsEntry(name: string, entry: unknown, available: number): GGUFTensor {
	const subject = `safetensors entry ${renderQuoted(name)}`
	if (!isRecord(entry)) {
		throw new LearnError(`The ${subject} is not an object.`, { code: 'FORMAT', context: { name } })
	}
	const format = readJSONMember(entry, 'dtype', keyOf(GGUF_FORMATS), subject)
	const shape = readJSONMember(entry, 'shape', isIntegerList, subject)
	const [first, last] = readJSONMember(
		entry,
		'data_offsets',
		(value): value is readonly number[] => isIntegerList(value) && value.length === 2,
		subject,
	)
	const begin = first ?? 0
	const end = last ?? 0
	const expected = computeElements(shape) * GGUF_ELEMENT_BYTES[format]
	if (begin > end || end > available || end - begin !== expected) {
		throw new LearnError(
			`The ${subject} spans data bytes ${begin} to ${end}; its ${format} shape [${shape.join(', ')}] needs ${expected} bytes within the ${available}-byte data section.`,
			{ code: 'FORMAT', context: { name, begin, end, available } },
		)
	}
	return { name, dimensions: shape.toReversed(), format, offset: begin }
}

/**
 * Computes the GGUF extents, innermost first, of one Llama tensor from its GGUF name suffix.
 *
 * @remarks
 * Thrown with the `ARGUMENT` code for a suffix outside `LLAMA_TENSORS` and `LLAMA_BLOCK_TENSORS`.
 *
 * @param suffix - The GGUF name, or for a block tensor the part after `blk.<n>.`
 * @param architecture - The decoder's shape
 * @returns The extents
 *
 * @example
 * ```ts
 * computeLlamaDimensions('attn_k.weight', architecture) // [576, 192]
 * ```
 */
export function computeLlamaDimensions(
	suffix: string,
	architecture: Architecture,
): readonly number[] {
	const { dimension, queries, groups, width, vocabulary } = architecture
	const head = dimension / queries
	switch (suffix) {
		case 'token_embd.weight':
		case 'output.weight':
			return [dimension, vocabulary]
		case 'attn_norm.weight':
		case 'ffn_norm.weight':
		case 'output_norm.weight':
			return [dimension]
		case 'attn_q.weight':
			return [dimension, queries * head]
		case 'attn_k.weight':
		case 'attn_v.weight':
			return [dimension, groups * head]
		case 'attn_output.weight':
			return [queries * head, dimension]
		case 'ffn_gate.weight':
		case 'ffn_up.weight':
			return [dimension, width]
		case 'ffn_down.weight':
			return [width, dimension]
		default:
			throw new LearnError(`No Llama tensor has the GGUF suffix ${renderQuoted(suffix)}.`, {
				code: 'ARGUMENT',
				context: { suffix },
			})
	}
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
					computeLlamaDimensions(target, architecture),
				] as const,
		),
	).flat()
	const outer = Object.entries(LLAMA_TENSORS).map(
		([source, target]) => [source, target, computeLlamaDimensions(target, architecture)] as const,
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
 * Imports a Hugging Face Llama base model into the bytes of a GGUF base file.
 *
 * @remarks
 * Reads the weights from safetensors bytes, the tokenizer from `tokenizer.json` text, and the shape
 * from `config.json` text, and writes one GGUF file with the llama.cpp conventions: the metadata
 * `configToMetadata` and `tokenizerToMetadata` project, the tensors renamed as `LLAMA_TENSORS` and
 * `LLAMA_BLOCK_TENSORS` map them and kept in their stored format, the query and key projections
 * reordered by `interleaveRotary`, and the output projection omitted when the checkpoint ties it to
 * the embedding. Thrown with the `FORMAT` code when an input cannot be read, the token count differs
 * from `vocab_size`, the checkpoint lacks a tensor or holds one the importer does not map, or a
 * tensor's shape differs from the one the configuration implies.
 *
 * @param weights - The `model.safetensors` bytes
 * @param tokenizer - The `tokenizer.json` text
 * @param config - The `config.json` text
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
): Uint8Array<ArrayBuffer> {
	const metadata = new Map([...configToMetadata(config), ...tokenizerToMetadata(tokenizer)])
	const architecture = readArchitecture(metadata)
	const tokens = readMetadataStrings(metadata, GGUF_KEYS.tokens)?.length ?? 0
	if (tokens !== architecture.vocabulary) {
		throw new LearnError(
			`The tokenizer holds ${tokens} tokens and config.json declares a vocab_size of ${architecture.vocabulary}; the importer reads them equal.`,
			{ code: 'FORMAT', context: { tokens, vocabulary: architecture.vocabulary } },
		)
	}
	const [sources, start] = readSafetensors(weights)
	const named = new Map(sources.map((tensor) => [tensor.name, tensor]))
	const plan = listLlamaTensors(architecture, !named.has('lm_head.weight'))
	const planned = new Set(plan.map(([source]) => source))
	const unmapped = sources.find((tensor) => !planned.has(tensor.name))
	if (unmapped !== undefined) {
		throw new LearnError(
			`The checkpoint holds the tensor ${renderQuoted(unmapped.name)}, which no Llama GGUF tensor maps.`,
			{ code: 'FORMAT', context: { name: unmapped.name } },
		)
	}
	const pairs = plan.map(([source, target, dimensions]) => {
		const tensor = named.get(source)
		if (tensor === undefined) {
			throw new LearnError(`The checkpoint lacks the tensor ${renderQuoted(source)}.`, {
				code: 'FORMAT',
				context: { name: source },
			})
		}
		if (
			tensor.dimensions.length !== dimensions.length ||
			tensor.dimensions.some((extent, index) => extent !== dimensions[index])
		) {
			throw new LearnError(
				`The tensor ${renderQuoted(source)} has extents [${tensor.dimensions.join(', ')}]; config.json implies [${dimensions.join(', ')}].`,
				{ code: 'FORMAT', context: { name: source } },
			)
		}
		return [tensor, target] as const
	})
	const sizes = pairs.map(([tensor]) => computeTensorBytes(tensor))
	const offsets: number[] = []
	let position = 0
	for (let index = 0; index < sizes.length; index += 1) {
		offsets.push(position)
		position = alignOffset(position + (sizes[index] ?? 0), GGUF_ALIGNMENT)
	}
	const data = new Uint8Array(position)
	const tensors = pairs.map(([tensor, target], index): GGUFTensor => {
		const offset = offsets[index] ?? 0
		const stored = weights.subarray(
			start + tensor.offset,
			start + tensor.offset + (sizes[index] ?? 0),
		)
		const row = (tensor.dimensions[0] ?? 0) * GGUF_ELEMENT_BYTES[tensor.format]
		const heads = target.endsWith('.attn_q.weight')
			? architecture.queries
			: target.endsWith('.attn_k.weight')
				? architecture.groups
				: undefined
		data.set(heads === undefined ? stored : interleaveRotary(stored, heads, row), offset)
		return { name: target, dimensions: tensor.dimensions, format: tensor.format, offset }
	})
	return buildGGUF(metadata, tensors, data)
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
 * Merges a word's symbols by a BPE merge list until no adjacent pair has a rank.
 *
 * @remarks
 * Each step merges the leftmost occurrence of the pair ranked first, which yields what merging every
 * occurrence of that pair at once yields.
 *
 * @param symbols - The word's symbols, one byte-level character each
 * @param ranks - Each merge, as `"a b"`, by rank
 * @returns The merged symbols
 *
 * @example
 * ```ts
 * mergeSymbols(['a', 'b', 'c'], new Map([['a b', 0], ['ab c', 1]])) // ['abc']
 * ```
 */
export function mergeSymbols(
	symbols: readonly string[],
	ranks: ReadonlyMap<string, number>,
): readonly string[] {
	let merged = symbols
	for (let step = 1; step < symbols.length; step += 1) {
		const index = findMergePair(merged, ranks)
		if (index === undefined) break
		merged = [
			...merged.slice(0, index),
			`${merged[index] ?? ''}${merged[index + 1] ?? ''}`,
			...merged.slice(index + 2),
		]
	}
	return merged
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
 * repeats, a byte's character from `buildByteTable` is not a token, a merge is not two tokens whose
 * join is a token, or `begin` is not a token id.
 *
 * @param tokens - The tokens, by id
 * @param types - Each token's type, by id
 * @param merges - The merges, each as `"a b"`, in rank order
 * @param begin - The id to prepend to every encoding, if any
 *
 * @example
 * ```ts
 * checkVocabulary(['a'], [1], [], undefined) // throws: the byte characters are not all tokens
 * ```
 */
export function checkVocabulary(
	tokens: readonly string[],
	types: readonly number[],
	merges: readonly string[],
	begin: number | undefined,
): void {
	const known = new Set(tokens)
	const missing = buildByteTable().find((character) => !known.has(character))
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
		missing === undefined ? undefined : `no token for the byte character ${renderQuoted(missing)}`,
		broken === undefined
			? undefined
			: `the merge ${renderQuoted(broken)}, which is not two tokens joining into a token`,
		begin === undefined || (Number.isInteger(begin) && begin >= 0 && begin < tokens.length)
			? undefined
			: `the prepended id ${String(begin)}, which is not a token id`,
	].filter((fault) => fault !== undefined)
	if (faults.length > 0) {
		throw new LearnError(`The tokenizer vocabulary holds ${faults.join('; ')}.`, {
			code: 'FORMAT',
			context: { faults },
		})
	}
}
