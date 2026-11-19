import type { GGUFTensor, GGUFValue } from '@src/core'
import {
	admitHeadRecord,
	alignOffset,
	buildByteTable,
	buildGGUF,
	buildSourceError,
	checkAborted,
	checkBytes,
	checkGGUFNumber,
	checkGGUFTensors,
	checkRange,
	checkVocabulary,
	computeElements,
	computeLlamaDimensions,
	computeTensorBytes,
	concatBytes,
	configToMetadata,
	decodeUTF8,
	encodeGGUFBigInts,
	encodeGGUFNumbers,
	encodeGGUFString,
	encodeGGUFTensor,
	encodeGGUFValue,
	escapePattern,
	extractTruncation,
	findGGUFEncoding,
	findGGUFFormat,
	findMergePair,
	GGUF_CHUNK,
	GGUF_ENCODINGS,
	GGUF_FORMATS,
	headRecordToMetadata,
	importBase,
	interleaveRotary,
	LearnError,
	listLlamaTensors,
	matchesPrintable,
	MemorySource,
	mergeSymbols,
	nestEntries,
	readArchitecture,
	readGGUF,
	readGGUFHeader,
	readGGUFPrefix,
	readGGUFTensor,
	readHeadRecord,
	readMerges,
	readMetadataBoolean,
	readMetadataInteger,
	readMetadataIntegers,
	readMetadataNumber,
	readMetadataString,
	readMetadataStrings,
	readSafetensors,
	readTokenizerPre,
	renderQuoted,
	requireMetadata,
	splitPieces,
	tokenizerToMetadata,
	widenHalf,
	widenTensor,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildConfigJSON,
	buildFixtureAdded,
	buildFixtureCheckpoint,
	buildFixtureModel,
	buildFixtureTokens,
	buildFixtureTypes,
	buildFixtureValues,
	buildHandGGUF,
	buildSafetensors,
	buildSafetensorsHeader,
	buildTokenizerJSON,
	createRecordingSource,
	encodeBF16,
	encodeHandString,
	encodeUnsigned,
	FIXTURE_MERGES,
	FIXTURE_TARGETS,
	FIXTURE_TENSORS,
	GGUF_REFUSALS,
	HAND_DATA,
	HAND_FILE,
	HAND_METADATA,
	HEAD_RECORD_FIXTURE,
} from '../../setup.js'

describe('byte and range helpers', () => {
	it('aligns an offset up to the next multiple', () => {
		expect([0, 1, 32, 33, 64].map((offset) => alignOffset(offset, 32))).toStrictEqual([
			0, 32, 32, 64, 64,
		])
	})

	it('counts elements and tensor bytes', () => {
		expect(computeElements([576, 49152])).toBe(28_311_552)
		expect(computeElements([])).toBe(1)
		const tensor: GGUFTensor = { name: 'w', dimensions: [3, 2], format: 'BF16', offset: 0 }
		expect(computeTensorBytes(tensor)).toBe(12)
		expect(computeTensorBytes({ ...tensor, format: 'F32' })).toBe(24)
	})

	it('quotes and caps untrusted text', () => {
		expect(renderQuoted('blk.0')).toBe('"blk.0"')
		expect(renderQuoted('"\n')).toBe('"\\"\\n"')
		expect(renderQuoted('x'.repeat(500)).length).toBeLessThan(80)
	})

	it('throws ABORT for an aborted signal and nothing otherwise', () => {
		const reason = new Error('stop')
		expect(() => checkAborted(AbortSignal.abort(reason))).toThrow(
			expect.objectContaining({ code: 'ABORT', cause: reason }),
		)
		expect(() => checkAborted(new AbortController().signal)).not.toThrow()
		expect(() => checkAborted()).not.toThrow()
	})

	it('refuses a malformed range with ARGUMENT and a range past the end with SOURCE', () => {
		expect(() => checkRange(0, 4, 4)).not.toThrow()
		expect(() => checkRange(4, 0, 4)).not.toThrow()
		for (const [offset, length] of [
			[-1, 1],
			[0.5, 1],
			[0, -1],
			[Number.NaN, 1],
			[0, Number.POSITIVE_INFINITY],
		] as const) {
			expect(() => checkRange(offset, length, 4)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(() => checkRange(1, 4, 4)).toThrow(expect.objectContaining({ code: 'SOURCE' }))
	})

	it('keeps a learn error, maps an aborted signal to ABORT, and wraps the rest as SOURCE', () => {
		const owned = new LearnError('Owned.', { code: 'FORMAT' })
		expect(buildSourceError(owned, 'x')).toBe(owned)
		const host = new Error('ENOENT')
		expect(buildSourceError(host, 'Unreadable.')).toMatchObject({
			code: 'SOURCE',
			message: 'Unreadable.',
			cause: host,
		})
		const reason = new Error('stop')
		expect(buildSourceError(host, 'x', AbortSignal.abort(reason))).toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
	})

	it('decodes strict UTF-8 and refuses malformed bytes', () => {
		expect(decodeUTF8(Uint8Array.of(0x47, 0x47))).toBe('GG')
		expect(decodeUTF8(Uint8Array.of(0xc3, 0xa9))).toBe('é')
		expect(decodeUTF8(Uint8Array.of(0xff))).toBeUndefined()
		expect(decodeUTF8(Uint8Array.of(0xc3))).toBeUndefined()
	})

	it('joins byte arrays in order', () => {
		expect(
			Array.from(concatBytes([Uint8Array.of(1), new Uint8Array(0), Uint8Array.of(2, 3)])),
		).toStrictEqual([1, 2, 3])
		expect(concatBytes([]).length).toBe(0)
	})

	it('finds encodings and formats by identifier and nothing else', () => {
		for (const [name, code] of Object.entries(GGUF_ENCODINGS))
			expect(findGGUFEncoding(code)).toBe(name)
		for (const [name, code] of Object.entries(GGUF_FORMATS)) expect(findGGUFFormat(code)).toBe(name)
		expect(findGGUFEncoding(13)).toBeUndefined()
		expect(findGGUFEncoding(-1)).toBeUndefined()
		expect(findGGUFFormat(8)).toBeUndefined()
		expect(findGGUFFormat(2)).toBeUndefined()
	})
})

describe('readGGUFHeader', () => {
	it('reads every encoding, the tensors, and the data offset of a hand-written file', () => {
		const bytes = buildHandGGUF(HAND_FILE)
		const header = readGGUFHeader(bytes)
		expect(header.version).toBe(3)
		expect(header.metadata).toStrictEqual(HAND_METADATA)
		expect([...header.metadata.keys()]).toStrictEqual([...HAND_METADATA.keys()])
		expect(header.tensors).toStrictEqual([
			{ name: 'w', dimensions: [2, 3], format: 'F32', offset: 0 },
			{ name: 'b', dimensions: [4], format: 'BF16', offset: 32 },
		])
		expect(header.offset).toBe(bytes.length - HAND_DATA.length)
		expect(header.offset % 32).toBe(0)
	})

	it('reads version 2, which shares the version 3 layout', () => {
		expect(readGGUFHeader(buildHandGGUF({ version: 2 })).version).toBe(2)
	})

	it('reads a header from a prefix when the file size is given', () => {
		const bytes = buildHandGGUF(HAND_FILE)
		const header = readGGUFHeader(bytes.slice(0, bytes.length - HAND_DATA.length), bytes.length)
		expect(header.tensors.map((tensor) => tensor.name)).toStrictEqual(['w', 'b'])
	})

	it.each(GGUF_REFUSALS)('refuses %s with FORMAT', (_, bytes) => {
		expect(() => readGGUFHeader(bytes)).toThrow(
			expect.objectContaining({ name: 'LearnError', code: 'FORMAT' }),
		)
	})

	it('records the byte a truncated header needs, and only for a truncation', () => {
		expect(() => readGGUFHeader(buildHandGGUF(HAND_FILE).slice(0, 60))).toThrow(
			expect.objectContaining({ code: 'FORMAT', context: expect.objectContaining({ end: 64 }) }),
		)
		expect(extractTruncation(new LearnError('x', { code: 'FORMAT', context: { end: 64 } }))).toBe(
			64,
		)
		expect(extractTruncation(new LearnError('x', { code: 'FORMAT' }))).toBeUndefined()
		expect(
			extractTruncation(new LearnError('x', { code: 'SOURCE', context: { end: 4 } })),
		).toBeUndefined()
		expect(extractTruncation(new Error('x'))).toBeUndefined()
		expect(() => checkBytes(new DataView(new ArrayBuffer(4)), 2, 4)).toThrow(
			expect.objectContaining({ code: 'FORMAT', context: { offset: 2, end: 6, available: 4 } }),
		)
	})
})

describe('readGGUF', () => {
	it('grows a short prefix until the header fits and reads only from the start', async () => {
		const bytes = buildHandGGUF(HAND_FILE)
		const { source, recorder } = createRecordingSource(bytes)
		const header = await readGGUFPrefix(source, 16)
		expect(header).toStrictEqual(readGGUFHeader(bytes))
		expect(recorder.count).toBeGreaterThan(1)
		expect(recorder.calls.every(([offset]) => offset === 0)).toBe(true)
		const lengths = recorder.calls.map(([, length]) => length)
		expect(
			lengths
				.slice(1)
				.every((length, index) => length >= 2 * (lengths[index] ?? 0) || length === bytes.length),
		).toBe(true)
	})

	it('reads a header longer than the first chunk without reading the data', async () => {
		const tokens = Array.from({ length: 200_000 }, (_, index) => `token${index}`)
		const data = new Uint8Array(8 * 1024 * 1024)
		const bytes = buildGGUF(
			new Map<string, GGUFValue>([
				['tokenizer.ggml.tokens', { encoding: 'array', element: 'string', value: tokens }],
			]),
			[{ name: 'w', dimensions: [data.length / 4], format: 'F32', offset: 0 }],
			data,
		)
		const { source, recorder } = createRecordingSource(bytes)
		const header = await readGGUF(source)
		expect(header.metadata.get('tokenizer.ggml.tokens')).toStrictEqual({
			encoding: 'array',
			element: 'string',
			value: tokens,
		})
		expect(recorder.calls[0]).toStrictEqual([0, GGUF_CHUNK])
		expect(recorder.calls.every(([, length]) => length < bytes.length)).toBe(true)
	})

	it('reads a file shorter than the first chunk in one read', async () => {
		const bytes = buildHandGGUF(HAND_FILE)
		const { source, recorder } = createRecordingSource(bytes)
		await readGGUF(source)
		expect(recorder.calls).toStrictEqual([[0, bytes.length]])
	})

	it('refuses a file whose header is truncated at its end', async () => {
		await expect(
			readGGUF(new MemorySource(buildHandGGUF(HAND_FILE).slice(0, 60))),
		).rejects.toMatchObject({
			code: 'FORMAT',
		})
	})

	it('rejects with ABORT for an aborted signal', async () => {
		await expect(
			readGGUF(new MemorySource(buildHandGGUF(HAND_FILE)), AbortSignal.abort()),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('reads and widens a tensor through a byte source', async () => {
		const source = new MemorySource(buildHandGGUF(HAND_FILE))
		const header = await readGGUF(source)
		const [weights, bias] = header.tensors
		if (weights === undefined || bias === undefined)
			throw new Error('The hand file holds two tensors.')
		expect(Array.from(await readGGUFTensor(source, header, weights))).toStrictEqual([
			1, 2, 3, 4, 5, 6,
		])
		expect(Array.from(await readGGUFTensor(source, header, bias))).toStrictEqual([1, -2, 0.5, 3])
	})
})

describe('widenTensor', () => {
	it('widens BF16 as the high half of an f32', () => {
		expect(
			Array.from(
				widenTensor(Uint8Array.of(0x80, 0x3f, 0x00, 0xc0, 0x80, 0x7f, 0x80, 0xff), 'BF16'),
			),
		).toStrictEqual([1, -2, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY])
		expect(Object.is(widenTensor(Uint8Array.of(0x00, 0x80), 'BF16')[0], -0)).toBe(true)
	})

	it('widens F16 across normal, subnormal, signed zero, infinite, and NaN values', () => {
		expect(widenHalf(0x3c00)).toBe(1)
		expect(widenHalf(0xc000)).toBe(-2)
		expect(widenHalf(0x7bff)).toBe(65_504)
		expect(widenHalf(0x0001)).toBe(2 ** -24)
		expect(widenHalf(0x0400)).toBe(2 ** -14)
		expect(Object.is(widenHalf(0x8000), -0)).toBe(true)
		expect(widenHalf(0x7c00)).toBe(Number.POSITIVE_INFINITY)
		expect(widenHalf(0xfc00)).toBe(Number.NEGATIVE_INFINITY)
		expect(widenHalf(0x7e00)).toBeNaN()
		expect(Array.from(widenTensor(Uint8Array.of(0x00, 0x3c, 0x00, 0x38), 'F16'))).toStrictEqual([
			1, 0.5,
		])
	})

	it('reads F32 little-endian from an unaligned view', () => {
		const backing = new Uint8Array(9)
		backing.set(new Uint8Array(Float32Array.of(1.5, -3).buffer), 1)
		expect(Array.from(widenTensor(backing.subarray(1), 'F32'))).toStrictEqual([1.5, -3])
	})

	it('refuses data that is not a whole number of elements', () => {
		expect(() => widenTensor(Uint8Array.of(1, 2, 3), 'BF16')).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})
})

describe('buildGGUF', () => {
	it('writes the bytes a hand-written file holds, byte for byte', () => {
		const tensors: readonly GGUFTensor[] = [
			{ name: 'w', dimensions: [2, 3], format: 'F32', offset: 0 },
			{ name: 'b', dimensions: [4], format: 'BF16', offset: 32 },
		]
		expect(buildGGUF(HAND_METADATA, tensors, Uint8Array.from(HAND_DATA))).toStrictEqual(
			buildHandGGUF(HAND_FILE),
		)
	})

	it('round-trips through the reader, with a custom alignment', () => {
		const metadata = new Map<string, GGUFValue>([
			['general.alignment', { encoding: 'uint32', value: 64 }],
			['a.i64s', { encoding: 'array', element: 'int64', value: [-1n, 2n ** 62n] }],
			['a.empty', { encoding: 'array', element: 'string', value: [] }],
			['a.text', { encoding: 'string', value: 'naïve 😀' }],
		])
		const tensors: readonly GGUFTensor[] = [
			{ name: 'a', dimensions: [3], format: 'F16', offset: 0 },
			{ name: 'b', dimensions: [1, 2], format: 'F32', offset: 64 },
		]
		const header = readGGUFHeader(buildGGUF(metadata, tensors, new Uint8Array(72)))
		expect(header.metadata).toStrictEqual(metadata)
		expect(header.tensors).toStrictEqual(tensors)
		expect(header.offset % 64).toBe(0)
	})

	it('writes a file with no tensors and no metadata', () => {
		const header = readGGUFHeader(buildGGUF(new Map(), [], new Uint8Array(0)))
		expect(header).toStrictEqual({ version: 3, metadata: new Map(), tensors: [], offset: 32 })
	})

	it('encodes values as the hand encoder does', () => {
		expect(Array.from(encodeGGUFString('GG'))).toStrictEqual(encodeHandString('GG'))
		expect(Array.from(encodeGGUFNumbers('int16', [-300]))).toStrictEqual([0xd4, 0xfe])
		expect(Array.from(encodeGGUFBigInts('uint64', [2n ** 40n]))).toStrictEqual(
			encodeUnsigned(2n ** 40n, 8),
		)
		expect(Array.from(encodeGGUFValue({ encoding: 'uint8', value: 7 }))).toStrictEqual([
			0, 0, 0, 0, 7,
		])
		expect(encodeGGUFTensor({ name: 'a', dimensions: [2], format: 'F32', offset: 0 }).length).toBe(
			37,
		)
	})

	it('refuses a number its encoding cannot hold with ARGUMENT', () => {
		for (const [encoding, value] of [
			['uint8', 256],
			['uint8', -1],
			['int8', 128],
			['uint32', 1.5],
			['int32', Number.NaN],
			['uint16', Number.POSITIVE_INFINITY],
		] as const) {
			expect(() => checkGGUFNumber(encoding, value)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(() => checkGGUFNumber('float32', Number.NaN)).not.toThrow()
		expect(() => encodeGGUFBigInts('uint64', [-1n])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => encodeGGUFBigInts('int64', [2n ** 63n])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() =>
			buildGGUF(new Map([['k', { encoding: 'uint8', value: 300 }]]), [], new Uint8Array(0)),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})

	it('refuses tensor records that do not fit their data with ARGUMENT', () => {
		const tensor: GGUFTensor = { name: 't', dimensions: [2], format: 'F32', offset: 0 }
		const cases: ReadonlyArray<readonly GGUFTensor[]> = [
			[{ ...tensor, offset: 4 }],
			[{ ...tensor, dimensions: [32] }],
			[{ ...tensor, dimensions: [] }],
			[{ ...tensor, dimensions: [1, 1, 1, 1, 1] }],
			[{ ...tensor, dimensions: [0] }],
			[{ ...tensor, dimensions: [1.5] }],
			[{ ...tensor, offset: -32 }],
			[tensor, { ...tensor }],
			[
				{ ...tensor, dimensions: [16] },
				{ ...tensor, name: 'u', offset: 32 },
			],
		]
		for (const tensors of cases) {
			expect(() => checkGGUFTensors(tensors, 64, 32)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(() =>
			checkGGUFTensors([tensor, { ...tensor, name: 'u', offset: 32 }], 64, 32),
		).not.toThrow()
		expect(() =>
			buildGGUF(
				new Map([['general.alignment', { encoding: 'uint32', value: 0 }]]),
				[],
				new Uint8Array(0),
			),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})
})

describe('metadata readers', () => {
	const metadata = new Map<string, GGUFValue>([
		['i', { encoding: 'uint16', value: 7 }],
		['b', { encoding: 'uint64', value: 9n }],
		['h', { encoding: 'int64', value: 2n ** 60n }],
		['f', { encoding: 'float32', value: 0.5 }],
		['s', { encoding: 'string', value: 'x' }],
		['t', { encoding: 'bool', value: true }],
		['l', { encoding: 'array', element: 'string', value: ['a'] }],
		['n', { encoding: 'array', element: 'int32', value: [1, -2] }],
		['u', { encoding: 'array', element: 'uint64', value: [3n] }],
		['v', { encoding: 'array', element: 'float32', value: [0.5] }],
	])

	it('reads each value of its encoding and undefined for an absent key', () => {
		expect(readMetadataInteger(metadata, 'i')).toBe(7)
		expect(readMetadataInteger(metadata, 'b')).toBe(9)
		expect(readMetadataNumber(metadata, 'f')).toBe(0.5)
		expect(readMetadataNumber(metadata, 'i')).toBe(7)
		expect(readMetadataString(metadata, 's')).toBe('x')
		expect(readMetadataBoolean(metadata, 't')).toBe(true)
		expect(readMetadataStrings(metadata, 'l')).toStrictEqual(['a'])
		expect(readMetadataIntegers(metadata, 'n')).toStrictEqual([1, -2])
		expect(readMetadataIntegers(metadata, 'u')).toStrictEqual([3])
		for (const read of [
			readMetadataInteger,
			readMetadataNumber,
			readMetadataString,
			readMetadataBoolean,
			readMetadataStrings,
			readMetadataIntegers,
		]) {
			expect(read(metadata, 'absent')).toBeUndefined()
		}
	})

	it('refuses a value of another encoding with FORMAT', () => {
		for (const [read, key] of [
			[readMetadataInteger, 'f'],
			[readMetadataInteger, 'h'],
			[readMetadataNumber, 's'],
			[readMetadataString, 'i'],
			[readMetadataBoolean, 's'],
			[readMetadataStrings, 'n'],
			[readMetadataIntegers, 'v'],
			[readMetadataIntegers, 's'],
		] as const) {
			expect(() => read(metadata, key)).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		}
	})

	it('requires a present value', () => {
		expect(requireMetadata(3, 'k')).toBe(3)
		expect(() => requireMetadata(undefined, 'llama.block_count')).toThrow(
			expect.objectContaining({ code: 'FORMAT', context: { key: 'llama.block_count' } }),
		)
	})
})

describe('readArchitecture', () => {
	const llama = new Map<string, GGUFValue>([
		['general.architecture', { encoding: 'string', value: 'llama' }],
		['llama.embedding_length', { encoding: 'uint32', value: 576 }],
		['llama.block_count', { encoding: 'uint32', value: 30 }],
		['llama.attention.head_count', { encoding: 'uint32', value: 9 }],
		['llama.attention.head_count_kv', { encoding: 'uint32', value: 3 }],
		['llama.feed_forward_length', { encoding: 'uint32', value: 1536 }],
		['llama.vocab_size', { encoding: 'uint32', value: 49_152 }],
		['llama.rope.freq_base', { encoding: 'float32', value: 100_000 }],
		['llama.attention.layer_norm_rms_epsilon', { encoding: 'float32', value: Math.fround(1e-5) }],
	])

	it('reads the decoder shape the llama keys record', () => {
		expect(readArchitecture(llama)).toStrictEqual({
			dimension: 576,
			layers: 30,
			queries: 9,
			groups: 3,
			width: 1536,
			vocabulary: 49_152,
			theta: 100_000,
			epsilon: Math.fround(1e-5),
		})
	})

	it('defaults the groups, the vocabulary, and theta as llama.cpp does', () => {
		const sparse = new Map(llama)
		sparse.delete('llama.attention.head_count_kv')
		sparse.delete('llama.vocab_size')
		sparse.delete('llama.rope.freq_base')
		sparse.set('tokenizer.ggml.tokens', { encoding: 'array', element: 'string', value: ['a', 'b'] })
		expect(readArchitecture(sparse)).toMatchObject({ groups: 9, vocabulary: 2, theta: 10_000 })
	})

	it('refuses another architecture, a missing key, and heads that do not divide', () => {
		const cases: ReadonlyArray<readonly [string, GGUFValue | undefined]> = [
			['general.architecture', { encoding: 'string', value: 'gpt2' }],
			['general.architecture', undefined],
			['llama.block_count', undefined],
			['llama.attention.layer_norm_rms_epsilon', undefined],
			['llama.attention.head_count', { encoding: 'uint32', value: 7 }],
			['llama.attention.head_count_kv', { encoding: 'uint32', value: 2 }],
			['llama.block_count', { encoding: 'uint32', value: 0 }],
			['llama.attention.layer_norm_rms_epsilon', { encoding: 'float32', value: 0 }],
			['llama.block_count', { encoding: 'string', value: '30' }],
		]
		for (const [key, value] of cases) {
			const changed = new Map(llama)
			if (value === undefined) changed.delete(key)
			else changed.set(key, value)
			expect(() => readArchitecture(changed)).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		}
	})
})

describe('head records', () => {
	it('round-trips a record through a built and read head file', () => {
		const bytes = buildGGUF(headRecordToMetadata(HEAD_RECORD_FIXTURE), [], new Uint8Array(0))
		expect(readHeadRecord(readGGUFHeader(bytes).metadata)).toEqual(HEAD_RECORD_FIXTURE)
	})

	it('stores each member under its orkestrel key and encoding', () => {
		const metadata = headRecordToMetadata(HEAD_RECORD_FIXTURE)
		expect(metadata.get('orkestrel.depth')).toStrictEqual({ encoding: 'uint32', value: 18 })
		expect(metadata.get('orkestrel.calibration.temperature')).toStrictEqual({
			encoding: 'float64',
			value: 1.4,
		})
		expect(metadata.get('orkestrel.metrics.auc')).toStrictEqual({
			encoding: 'float64',
			value: 0.93,
		})
		expect([...metadata.keys()].every((key) => key.startsWith('orkestrel.'))).toBe(true)
	})

	it('round-trips a record with no metric', () => {
		const record = { ...HEAD_RECORD_FIXTURE, metrics: {} }
		expect(readHeadRecord(headRecordToMetadata(record))).toEqual(record)
	})

	it('refuses a record with an extra member, at the top or nested, with RECORD', () => {
		const metadata = new Map(headRecordToMetadata(HEAD_RECORD_FIXTURE))
		metadata.set('orkestrel.color', { encoding: 'string', value: 'red' })
		expect(() => readHeadRecord(metadata)).toThrow(expect.objectContaining({ code: 'RECORD' }))
		const nested = new Map(headRecordToMetadata(HEAD_RECORD_FIXTURE))
		nested.set('orkestrel.calibration.scale', { encoding: 'float64', value: 2 })
		expect(() => readHeadRecord(nested)).toThrow(expect.objectContaining({ code: 'RECORD' }))
		expect(() => admitHeadRecord({ ...HEAD_RECORD_FIXTURE, color: 'red' })).toThrow(
			expect.objectContaining({ code: 'RECORD' }),
		)
	})

	it('refuses a record with a missing member with RECORD', () => {
		for (const key of [
			'orkestrel.seed',
			'orkestrel.base',
			'orkestrel.calibration.bias',
			'orkestrel.labels',
		]) {
			const metadata = new Map(headRecordToMetadata(HEAD_RECORD_FIXTURE))
			metadata.delete(key)
			expect(() => readHeadRecord(metadata)).toThrow(expect.objectContaining({ code: 'RECORD' }))
		}
	})

	it('refuses a member of the wrong shape and broken cross-member invariants with RECORD', () => {
		const cases: ReadonlyArray<readonly [string, GGUFValue]> = [
			['orkestrel.depth', { encoding: 'string', value: '18' }],
			['orkestrel.depth', { encoding: 'float64', value: 0 }],
			['orkestrel.pooling', { encoding: 'string', value: 'max' }],
			['orkestrel.base', { encoding: 'string', value: 'A'.repeat(64) }],
			['orkestrel.seed', { encoding: 'int64', value: 7n }],
			['orkestrel.calibration.temperature', { encoding: 'float64', value: 0 }],
			['orkestrel.calibration.bias', { encoding: 'array', element: 'float64', value: [0, 0] }],
			['orkestrel.labels', { encoding: 'array', element: 'string', value: ['a', 'a', 'b'] }],
			['orkestrel.labels', { encoding: 'array', element: 'string', value: ['a'] }],
			['orkestrel.calibration', { encoding: 'float64', value: 1 }],
			['orkestrel.metrics.auc', { encoding: 'float64', value: Number.NaN }],
		]
		for (const [key, value] of cases) {
			const metadata = new Map(headRecordToMetadata(HEAD_RECORD_FIXTURE))
			metadata.set(key, value)
			expect(() => readHeadRecord(metadata)).toThrow(expect.objectContaining({ code: 'RECORD' }))
		}
	})

	it('refuses a file with no record, and a metric name that cannot be one key segment', () => {
		expect(() => readHeadRecord(new Map())).toThrow(expect.objectContaining({ code: 'RECORD' }))
		for (const name of ['', 'a.b']) {
			expect(() =>
				headRecordToMetadata({ ...HEAD_RECORD_FIXTURE, metrics: { [name]: 1 } }),
			).toThrow(expect.objectContaining({ code: 'RECORD' }))
		}
	})

	it('nests dotted paths and refuses a key that is both a value and a record', () => {
		expect(
			nestEntries([
				[['a'], 1],
				[['b', 'c'], 2],
				[['b', 'd'], 3],
			]),
		).toStrictEqual({ a: 1, b: { c: 2, d: 3 } })
		expect(() =>
			nestEntries([
				[['b'], 1],
				[['b', 'c'], 2],
			]),
		).toThrow(expect.objectContaining({ code: 'RECORD' }))
	})
})

describe('safetensors', () => {
	it('reads entries with GGUF-ordered extents and data-section offsets', () => {
		const bytes = buildSafetensors([
			{ name: 'a', dtype: 'BF16', shape: [2, 3], bytes: new Uint8Array(12) },
			{ name: 'b', dtype: 'F32', shape: [2], bytes: new Uint8Array(8) },
		])
		const [tensors, start] = readSafetensors(bytes)
		expect(tensors).toStrictEqual([
			{ name: 'a', dimensions: [3, 2], format: 'BF16', offset: 0 },
			{ name: 'b', dimensions: [2], format: 'F32', offset: 12 },
		])
		expect(start).toBe(bytes.length - 20)
	})

	it('refuses each malformed file with FORMAT', () => {
		const entry = { name: 'a', dtype: 'F32', shape: [2], bytes: new Uint8Array(8) }
		const cases: readonly Uint8Array[] = [
			buildSafetensors([entry]).slice(0, 4),
			Uint8Array.from(encodeUnsigned(2n ** 40n, 8)),
			buildSafetensorsHeader('not json'),
			buildSafetensorsHeader('[1]'),
			Uint8Array.from([...encodeUnsigned(1, 8), 0xff]),
			buildSafetensors([{ ...entry, dtype: 'I8' }]),
			buildSafetensors([{ ...entry, shape: [3] }]),
			buildSafetensors([{ ...entry, shape: [-2] }]),
			buildSafetensorsHeader('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}'),
			buildSafetensorsHeader('{"a":{"dtype":"F32","shape":[2]}}'),
			Uint8Array.from([
				...buildSafetensorsHeader(
					'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
				),
				0,
				0,
				0,
				0,
			]),
		]
		for (const bytes of cases) {
			expect(() => readSafetensors(bytes)).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		}
	})
})

describe('configToMetadata', () => {
	it('projects the configuration into llama and special-token keys', () => {
		const metadata = configToMetadata(buildConfigJSON())
		expect(metadata.get('general.architecture')).toStrictEqual({
			encoding: 'string',
			value: 'llama',
		})
		expect(readArchitecture(metadata)).toStrictEqual({
			dimension: 8,
			layers: 1,
			queries: 2,
			groups: 1,
			width: 12,
			vocabulary: 264,
			theta: 10_000,
			epsilon: Math.fround(1e-5),
		})
		expect(metadata.get('llama.rope.dimension_count')).toStrictEqual({
			encoding: 'uint32',
			value: 4,
		})
		expect(metadata.get('llama.context_length')).toStrictEqual({ encoding: 'uint32', value: 64 })
		expect(metadata.get('tokenizer.ggml.bos_token_id')).toStrictEqual({
			encoding: 'uint32',
			value: 0,
		})
		expect(metadata.get('tokenizer.ggml.eos_token_id')).toStrictEqual({
			encoding: 'uint32',
			value: 0,
		})
	})

	it('defaults the key-value heads, theta, and the context', () => {
		const metadata = configToMetadata(
			buildConfigJSON({
				num_key_value_heads: undefined,
				rope_theta: undefined,
				max_position_embeddings: undefined,
				bos_token_id: undefined,
			}),
		)
		expect(metadata.get('llama.attention.head_count_kv')).toStrictEqual({
			encoding: 'uint32',
			value: 2,
		})
		expect(metadata.get('llama.context_length')).toStrictEqual({ encoding: 'uint32', value: 2048 })
		expect(metadata.has('tokenizer.ggml.bos_token_id')).toBe(false)
	})

	it('refuses a configuration the projection cannot read with FORMAT', () => {
		for (const changes of [
			{ model_type: 'mistral' },
			{ hidden_act: 'gelu' },
			{ rope_scaling: { type: 'linear', factor: 2 } },
			{ attention_bias: true },
			{ hidden_size: 0 },
			{ num_attention_heads: 3 },
			{ num_key_value_heads: 3, num_attention_heads: 2 },
			{ head_dim: 8 },
			{ rms_norm_eps: -1 },
		]) {
			expect(() => configToMetadata(buildConfigJSON(changes))).toThrow(
				expect.objectContaining({ code: 'FORMAT' }),
			)
		}
		expect(() => configToMetadata('[]')).toThrow(expect.objectContaining({ code: 'FORMAT' }))
	})
})

describe('tokenizerToMetadata', () => {
	it('projects the vocabulary, its types, its merges, and the SmolLM pre-tokenizer', () => {
		const metadata = tokenizerToMetadata(buildTokenizerJSON())
		expect(metadata.get('tokenizer.ggml.model')).toStrictEqual({
			encoding: 'string',
			value: 'gpt2',
		})
		expect(metadata.get('tokenizer.ggml.pre')).toStrictEqual({
			encoding: 'string',
			value: 'smollm',
		})
		expect(readMetadataStrings(metadata, 'tokenizer.ggml.tokens')).toStrictEqual(
			buildFixtureTokens(),
		)
		expect(readMetadataIntegers(metadata, 'tokenizer.ggml.token_type')).toStrictEqual(
			buildFixtureTypes(),
		)
		expect(readMetadataStrings(metadata, 'tokenizer.ggml.merges')).toStrictEqual(FIXTURE_MERGES)
		expect(metadata.get('tokenizer.ggml.add_bos_token')).toStrictEqual({
			encoding: 'bool',
			value: false,
		})
	})

	it('reads the GPT-2 pre-tokenizer and the string merge form', () => {
		expect(
			readTokenizerPre({
				pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false, use_regex: true },
			}),
		).toBe('gpt-2')
		expect(readMerges([['a', 'b'], 'c d'])).toStrictEqual(['a b', 'c d'])
		expect(() => readMerges(['a b c'])).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		expect(() => readMerges('a b')).toThrow(expect.objectContaining({ code: 'FORMAT' }))
	})

	it('marks a non-special added token as defined', () => {
		const metadata = tokenizerToMetadata(
			buildTokenizerJSON({ added_tokens: [buildFixtureAdded({ special: false })] }),
		)
		expect(readMetadataIntegers(metadata, 'tokenizer.ggml.token_type')?.[0]).toBe(4)
	})

	it('refuses a definition the projection cannot read with FORMAT', () => {
		const cases: ReadonlyArray<Readonly<Record<string, unknown>>> = [
			{ normalizer: { type: 'NFC' } },
			{ pre_tokenizer: { type: 'Metaspace' } },
			{ pre_tokenizer: { type: 'ByteLevel', add_prefix_space: true } },
			{ decoder: { type: 'Metaspace' } },
			{ post_processor: { type: 'TemplateProcessing' } },
			{ model: buildFixtureModel({ type: 'WordPiece' }) },
			{ model: buildFixtureModel({ byte_fallback: true }) },
			{ model: buildFixtureModel({}, { he: 300 }) },
			{ model: buildFixtureModel({}, { extra: 5 }) },
			{ model: buildFixtureModel({}, { he: -1 }) },
			{ added_tokens: [buildFixtureAdded({ lstrip: true })] },
			{ added_tokens: [buildFixtureAdded({ content: 'other' })] },
			{ added_tokens: ['x'] },
		]
		for (const changes of cases) {
			expect(() => tokenizerToMetadata(buildTokenizerJSON(changes))).toThrow(
				expect.objectContaining({ code: 'FORMAT' }),
			)
		}
	})
})

describe('importBase', () => {
	it('imports a tied checkpoint into a GGUF file the reader reads back', () => {
		const base = importBase(buildFixtureCheckpoint(true), buildTokenizerJSON(), buildConfigJSON())
		const header = readGGUFHeader(base)
		expect(header.metadata).toStrictEqual(
			new Map([
				...configToMetadata(buildConfigJSON()),
				...tokenizerToMetadata(buildTokenizerJSON()),
			]),
		)
		expect(header.tensors.map((tensor) => tensor.name)).toStrictEqual(FIXTURE_TARGETS)
		expect(
			header.tensors.every((tensor) => tensor.format === 'BF16' && tensor.offset % 32 === 0),
		).toBe(true)
		expect(header.tensors.map((tensor) => tensor.dimensions)).toStrictEqual(
			FIXTURE_TENSORS.map(([, shape]) => shape.toReversed()),
		)
	})

	it('keeps every value, reordering only the query and key rows into interleaved heads', async () => {
		const base = importBase(buildFixtureCheckpoint(true), buildTokenizerJSON(), buildConfigJSON())
		const source = new MemorySource(base)
		const header = await readGGUF(source)
		const orders = new Map([
			['blk.0.attn_q.weight', [0, 2, 1, 3, 4, 6, 5, 7]],
			['blk.0.attn_k.weight', [0, 2, 1, 3]],
		])
		for (const [index, tensor] of header.tensors.entries()) {
			const [, shape] = FIXTURE_TENSORS[index] ?? ['', [0]]
			const columns = shape[1] ?? shape[0] ?? 0
			const values = buildFixtureValues(index, computeElements(shape))
			const order =
				orders.get(tensor.name) ??
				Array.from({ length: shape.length === 2 ? (shape[0] ?? 0) : 1 }, (_, row) => row)
			const expected =
				shape.length === 2
					? order.flatMap((row) => values.slice(row * columns, (row + 1) * columns))
					: values
			expect(Array.from(await readGGUFTensor(source, header, tensor))).toStrictEqual(expected)
		}
	})

	it('imports an untied checkpoint with its output projection last', () => {
		const header = readGGUFHeader(
			importBase(buildFixtureCheckpoint(false), buildTokenizerJSON(), buildConfigJSON()),
		)
		expect(header.tensors.at(-1)).toMatchObject({ name: 'output.weight', dimensions: [8, 264] })
	})

	it('refuses a checkpoint that lacks a tensor, holds an unmapped one, or disagrees with the configuration', () => {
		const tokenizer = buildTokenizerJSON()
		const config = buildConfigJSON()
		const extra = buildSafetensors([
			...FIXTURE_TENSORS.map(([name, shape]) => ({
				name,
				dtype: 'BF16',
				shape,
				bytes: new Uint8Array(computeElements(shape) * 2),
			})),
			{ name: 'model.rotary.inv_freq', dtype: 'F32', shape: [2], bytes: new Uint8Array(8) },
		])
		const missing = buildSafetensors(
			FIXTURE_TENSORS.slice(1).map(([name, shape]) => ({
				name,
				dtype: 'BF16',
				shape,
				bytes: new Uint8Array(computeElements(shape) * 2),
			})),
		)
		for (const [weights, text, settings] of [
			[extra, tokenizer, config],
			[missing, tokenizer, config],
			[buildFixtureCheckpoint(true), tokenizer, buildConfigJSON({ intermediate_size: 16 })],
			[buildFixtureCheckpoint(true), tokenizer, buildConfigJSON({ vocab_size: 265 })],
		] as const) {
			expect(() => importBase(weights, text, settings)).toThrow(
				expect.objectContaining({ code: 'FORMAT' }),
			)
		}
	})

	it('reorders rotary rows into interleaved pairs within each head', () => {
		expect(Array.from(interleaveRotary(Uint8Array.of(0, 1, 2, 3, 4, 5, 6, 7), 2, 1))).toStrictEqual(
			[0, 2, 1, 3, 4, 6, 5, 7],
		)
		expect(
			Array.from(interleaveRotary(Uint8Array.of(10, 11, 20, 21, 30, 31, 40, 41), 1, 2)),
		).toStrictEqual([10, 11, 30, 31, 20, 21, 40, 41])
		expect(() => interleaveRotary(new Uint8Array(6), 1, 1)).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(Array.from(encodeBF16([1]))).toStrictEqual([0x80, 0x3f])
	})

	it('lists Llama tensors in GGUF order with their extents', () => {
		const architecture = readArchitecture(configToMetadata(buildConfigJSON()))
		expect(
			listLlamaTensors(architecture, true).map(([source, target]) => [source, target]),
		).toStrictEqual(FIXTURE_TENSORS.map(([name], index) => [name, FIXTURE_TARGETS[index]]))
		expect(listLlamaTensors(architecture, false).at(-1)).toStrictEqual([
			'lm_head.weight',
			'output.weight',
			[8, 264],
		])
		expect(computeLlamaDimensions('attn_output.weight', architecture)).toStrictEqual([8, 8])
		expect(() => computeLlamaDimensions('rope_freqs.weight', architecture)).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})
})

describe('byte-level BPE helpers', () => {
	it('builds the GPT-2 byte alphabet', () => {
		const table = buildByteTable()
		expect(table).toHaveLength(256)
		expect(new Set(table).size).toBe(256)
		expect(table[33]).toBe('!')
		expect(table[32]).toBe('Ġ')
		expect(table[0]).toBe('Ā')
		expect(table[10]).toBe('Ċ')
		expect(table[173]).toBe('Ń')
		expect(matchesPrintable(65)).toBe(true)
		expect(matchesPrintable(173)).toBe(false)
	})

	it('splits text into matches and gaps', () => {
		expect(splitPieces('ab12c', /\p{N}/gu)).toStrictEqual(['ab', '1', '2', 'c'])
		expect(splitPieces('', /\p{N}/gu)).toStrictEqual([])
		expect(splitPieces('abc', /\p{N}/gu)).toStrictEqual(['abc'])
	})

	it('merges by rank, leftmost first, until no pair has a rank', () => {
		const ranks = new Map(FIXTURE_MERGES.map((merge, rank) => [merge, rank]))
		expect(findMergePair(['h', 'e', 'l', 'l'], ranks)).toBe(0)
		expect(findMergePair(['x', 'y'], ranks)).toBeUndefined()
		expect(mergeSymbols(['h', 'e', 'l', 'l', 'o'], ranks)).toStrictEqual(['hell', 'o'])
		expect(mergeSymbols(['l', 'l', 'l', 'l'], ranks)).toStrictEqual(['ll', 'll'])
		expect(mergeSymbols([], ranks)).toStrictEqual([])
	})

	it('escapes text for a literal pattern', () => {
		expect(new RegExp(escapePattern('<|a.b*|>')).test('x<|a.b*|>y')).toBe(true)
		expect(new RegExp(escapePattern('<|a.b*|>')).test('<|aXbb|>')).toBe(false)
		expect(new RegExp(escapePattern('<|a-b[c]{2}|>'), 'u').test('<|a-b[c]{2}|>')).toBe(true)
	})

	it('refuses a vocabulary encoding and decoding cannot rely on with FORMAT', () => {
		const tokens = buildFixtureTokens()
		const types = buildFixtureTypes()
		expect(() => checkVocabulary(tokens, types, FIXTURE_MERGES, 0)).not.toThrow()
		for (const [list, kinds, merges, begin] of [
			[tokens, types.slice(1), FIXTURE_MERGES, undefined],
			[[...tokens, 'he'], [...types, 1], FIXTURE_MERGES, undefined],
			[tokens.slice(0, 100), types.slice(0, 100), [], undefined],
			[tokens, types, ['x y'], undefined],
			[tokens, types, ['h e l'], undefined],
			[tokens, types, FIXTURE_MERGES, tokens.length],
		] as const) {
			expect(() => checkVocabulary(list, kinds, merges, begin)).toThrow(
				expect.objectContaining({ code: 'FORMAT' }),
			)
		}
	})
})
