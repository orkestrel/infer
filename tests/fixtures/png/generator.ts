// Writes the PNG decoder's fixtures beside this file: PNG files encoded from known pixels, the
// malformed files the decoder refuses, and the deflate streams `inflate` reads, with `manifest.json`,
// which holds each image's expected 8-bit red, green, and blue samples, the refusals, and each
// stream's plain bytes. Run from the checkout root:
//   node tests/fixtures/png/generator.ts
// Every value derives from a fixed seed, so a rerun writes the same bytes. The expected samples follow
// `stb_image`'s 3-channel load: a 16-bit sample's high byte, gray copied to each channel, gray under
// 8 bits scaled by 255, 85, or 17, a palette index replaced by its entry, and alpha dropped.
// Exit 0 when every file is written.
import { realpathSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { constants, crc32, deflateRawSync, deflateSync } from 'node:zlib'

/** Describes one image fixture: its size, its format, and how its file is laid out. */
export interface ImageSpec {
	readonly file: string
	readonly width: number
	readonly height: number
	readonly depth: number
	readonly color: number
	readonly interlaced: boolean
	readonly seed: number
	readonly entries?: number
	readonly level?: number
	readonly strategy?: number
	readonly split?: number
	readonly extras?: boolean
	readonly transparency?: boolean
	readonly apple?: boolean
	readonly trailing?: number
	readonly bare?: boolean
	readonly overlay?: boolean
}

/** Describes one chunk: its four-letter type and its data. */
export interface Chunk {
	readonly type: string
	readonly data: Uint8Array
}

/** Holds the directory this script writes into. */
export const DIRECTORY = dirname(fileURLToPath(import.meta.url))

/** Holds the eight bytes that open every PNG file. */
export const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10)

/** Lists the channels each colour type stores, a palette index counted as one. */
export const CHANNELS: Readonly<Record<number, number>> = Object.freeze({
	0: 1,
	2: 3,
	3: 1,
	4: 2,
	6: 4,
})

/** Lists the Adam7 passes as first column, first row, column step, and row step. */
export const PASSES: ReadonlyArray<readonly [number, number, number, number]> = Object.freeze([
	[0, 0, 8, 8],
	[4, 0, 8, 8],
	[0, 4, 4, 8],
	[2, 0, 4, 4],
	[0, 2, 2, 4],
	[1, 0, 2, 2],
	[0, 1, 1, 2],
])

/** Hashes a seed and an index to an unsigned 32-bit value, with no state between calls. */
export function hashValue(seed: number, index: number): number {
	const mixed = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(index + 0x632be5ab, 0xc2b2ae35)
	const first = Math.imul(mixed ^ (mixed >>> 16), 0x7feb352d)
	const second = Math.imul(first ^ (first >>> 15), 0x846ca68b)
	return (second ^ (second >>> 16)) >>> 0
}

/** Builds one chunk's bytes: its length, type, data, and CRC-32 checksum. */
export function buildChunk(chunk: Chunk): Uint8Array {
	const body = new Uint8Array(4 + chunk.data.length)
	body.set(Uint8Array.from(chunk.type, (letter) => letter.charCodeAt(0)))
	body.set(chunk.data, 4)
	const bytes = new Uint8Array(12 + chunk.data.length)
	const view = new DataView(bytes.buffer)
	view.setUint32(0, chunk.data.length)
	bytes.set(body, 4)
	view.setUint32(8 + chunk.data.length, crc32(body))
	return bytes
}

/** Joins byte arrays in order. */
export function joinBytes(parts: readonly Uint8Array[]): Uint8Array {
	const bytes = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0))
	let offset = 0
	for (let index = 0; index < parts.length; index += 1) {
		const part = parts[index] ?? new Uint8Array(0)
		bytes.set(part, offset)
		offset += part.length
	}
	return bytes
}

/** Builds a PNG file from its chunks. */
export function buildFile(chunks: readonly Chunk[]): Uint8Array {
	return joinBytes([SIGNATURE, ...chunks.map((chunk) => buildChunk(chunk))])
}

/** Builds an `IHDR` chunk's 13 bytes. */
export function buildHeader(
	width: number,
	height: number,
	depth: number,
	color: number,
	interlace: number,
): Uint8Array {
	const bytes = new Uint8Array(13)
	const view = new DataView(bytes.buffer)
	view.setUint32(0, width)
	view.setUint32(4, height)
	return Uint8Array.from(bytes, (byte, index) =>
		index === 8 ? depth : index === 9 ? color : index === 12 ? interlace : byte,
	)
}

/** Computes the value a PNG filter predicts from a byte's neighbours, as the PNG specification defines it. */
export function predictByte(filter: number, left: number, up: number, corner: number): number {
	const estimate = left + up - corner
	const toLeft = Math.abs(estimate - left)
	const toUp = Math.abs(estimate - up)
	const toCorner = Math.abs(estimate - corner)
	return filter === 1
		? left
		: filter === 2
			? up
			: filter === 3
				? Math.floor((left + up) / 2)
				: filter === 4
					? toLeft <= toUp && toLeft <= toCorner
						? left
						: toUp <= toCorner
							? up
							: corner
					: 0
}

/** Packs one row of samples into bytes: big-endian 16-bit samples, or samples under 8 bits from the high bit. */
export function packRow(samples: readonly number[], depth: number): Uint8Array {
	if (depth === 16)
		return Uint8Array.from({ length: samples.length * 2 }, (_, index) => {
			const sample = samples[Math.floor(index / 2)] ?? 0
			return index % 2 === 0 ? sample >>> 8 : sample & 255
		})
	if (depth === 8) return Uint8Array.from(samples)
	return Uint8Array.from({ length: Math.ceil((samples.length * depth) / 8) }, (_, byte) =>
		samples
			.slice((byte * 8) / depth, ((byte + 1) * 8) / depth)
			.reduce((sum, sample, index) => sum | (sample << (8 - depth - index * depth)), 0),
	)
}

/** Filters one packed row against the row before it with one filter type, as an encoder does. */
export function filterRow(
	row: Uint8Array,
	prior: Uint8Array,
	filter: number,
	step: number,
): Uint8Array {
	return Uint8Array.from({ length: row.length + 1 }, (_, index) => {
		if (index === 0) return filter
		const at = index - 1
		const left = at >= step ? (row[at - step] ?? 0) : 0
		const corner = at >= step ? (prior[at - step] ?? 0) : 0
		return ((row[at] ?? 0) - predictByte(filter, left, prior[at] ?? 0, corner)) & 255
	})
}

/** Computes one fixture's raw samples: each pixel's stored channels, or its palette index. */
export function computeSamples(spec: ImageSpec): readonly number[] {
	const channels = CHANNELS[spec.color] ?? 1
	const range = 2 ** spec.depth
	return Array.from({ length: spec.width * spec.height * channels }, (_, index) => {
		const value = hashValue(spec.seed, index)
		return spec.color === 3 && spec.entries !== undefined && spec.overlay !== true
			? value % Math.min(range, spec.entries + 1)
			: value % range
	})
}

/** Computes one fixture's palette: three bytes per entry. */
export function computePalette(spec: ImageSpec, entries: number): Uint8Array {
	return Uint8Array.from(
		{ length: entries * 3 },
		(_, index) => hashValue(spec.seed + 7, index) & 255,
	)
}

/** Computes the 8-bit red, green, and blue samples `stb_image` gives a fixture. */
export function computeExpected(
	spec: ImageSpec,
	samples: readonly number[],
	palette: Uint8Array,
): Uint8Array {
	const channels = CHANNELS[spec.color] ?? 1
	const scale = spec.depth < 8 ? ([0, 255, 85, 0, 17][spec.depth] ?? 1) : 1
	return Uint8Array.from({ length: spec.width * spec.height * 3 }, (_, index) => {
		const pixel = Math.floor(index / 3)
		const channel = index % 3
		const shift = spec.depth === 16 ? 8 : 0
		if (spec.color === 3) return palette[(samples[pixel] ?? 0) * 3 + channel] ?? 0
		if (spec.color === 0 || spec.color === 4)
			return ((samples[pixel * channels] ?? 0) >>> shift) * scale
		return (samples[pixel * channels + channel] ?? 0) >>> shift
	})
}

/** Computes one fixture's filtered image data: every pass's rows, each opened by its filter type. */
export function computeImageData(spec: ImageSpec, samples: readonly number[]): Uint8Array {
	const channels = CHANNELS[spec.color] ?? 1
	const step = spec.depth < 8 ? 1 : (channels * spec.depth) / 8
	const passes = spec.interlaced ? PASSES : [[0, 0, 1, 1] as const]
	const rows = passes.flatMap(([left, top, across, down]) => {
		const columns = Math.ceil((spec.width - left) / across)
		const count = Math.ceil((spec.height - top) / down)
		return columns > 0 && count > 0
			? [
					Array.from({ length: count }, (_, row) =>
						packRow(
							Array.from({ length: columns * channels }, (_slot, sample) => {
								const x = left + Math.floor(sample / channels) * across
								const y = top + row * down
								return samples[(y * spec.width + x) * channels + (sample % channels)] ?? 0
							}),
							spec.depth,
						),
					),
				]
			: []
	})
	const filtered = rows.flatMap((pass, passIndex) =>
		pass.map((row, rowIndex) =>
			filterRow(
				row,
				pass[rowIndex - 1] ?? new Uint8Array(row.length),
				(spec.seed + passIndex + rowIndex) % 5,
				step,
			),
		),
	)
	return joinBytes([...filtered, new Uint8Array(spec.trailing ?? 0)])
}

/** Builds one valid fixture's file and its expected samples. */
export function buildImage(spec: ImageSpec): readonly [file: Uint8Array, expected: Uint8Array] {
	const samples = computeSamples(spec)
	const entries = spec.entries ?? 2 ** Math.min(spec.depth, 8)
	const palette = spec.color === 3 ? computePalette(spec, entries) : new Uint8Array(0)
	const full = new Uint8Array(768)
	full.set(palette.subarray(0, Math.min(768, palette.length)))
	const overlay =
		spec.overlay === true
			? Uint8Array.from(palette.subarray(0, 6), (byte) => byte ^ 0xff)
			: undefined
	const effective =
		overlay === undefined
			? full
			: Uint8Array.from(full, (byte, index) => (index < 6 ? (overlay[index] ?? 0) : byte))
	const expected = computeExpected(spec, samples, effective)
	const data = computeImageData(spec, samples)
	const options = {
		level: spec.level ?? 6,
		strategy: spec.strategy ?? constants.Z_DEFAULT_STRATEGY,
	}
	const packed = spec.apple === true ? deflateRawSync(data, options) : deflateSync(data, options)
	const split = spec.split ?? packed.length
	const parts = Array.from({ length: Math.ceil(packed.length / split) }, (_, index) => ({
		type: 'IDAT',
		data: Uint8Array.from(packed.subarray(index * split, (index + 1) * split)),
	}))
	const chunks: readonly Chunk[] = [
		...(spec.apple === true ? [{ type: 'CgBI', data: Uint8Array.of(0x50, 0x00, 0x20, 0x06) }] : []),
		{
			type: 'IHDR',
			data: buildHeader(spec.width, spec.height, spec.depth, spec.color, spec.interlaced ? 1 : 0),
		},
		...(spec.extras === true ? [{ type: 'gAMA', data: Uint8Array.of(0, 0, 177, 143) }] : []),
		...(spec.color === 3 ? [{ type: 'PLTE', data: palette }] : []),
		...(overlay === undefined ? [] : [{ type: 'PLTE', data: overlay }]),
		...(spec.extras === true && spec.color === 2
			? [{ type: 'PLTE', data: Uint8Array.of(1, 2, 3) }]
			: []),
		...(spec.transparency === true
			? [
					{
						type: 'tRNS',
						data:
							spec.color === 3
								? Uint8Array.of(0, 128)
								: new Uint8Array((CHANNELS[spec.color] ?? 1) * 2),
					},
				]
			: []),
		...(spec.extras === true ? [{ type: 'IDAT', data: new Uint8Array(0) }] : []),
		...parts.flatMap((part, index) =>
			spec.extras === true && index === 1
				? [
						{
							type: 'tEXt',
							data: Uint8Array.from('Title\0fixture', (letter) => letter.charCodeAt(0)),
						},
						part,
					]
				: [part],
		),
		...(spec.extras === true ? [{ type: 'abCd', data: Uint8Array.of(9, 9) }] : []),
		{ type: 'IEND', data: new Uint8Array(0) },
	]
	const file = buildFile(chunks)
	return [spec.bare === true ? file.subarray(0, file.length - 4) : file, expected]
}

/** Lists every valid image fixture. */
export const IMAGES: readonly ImageSpec[] = Object.freeze([
	...[
		[0, 1],
		[0, 2],
		[0, 4],
		[0, 8],
		[0, 16],
		[2, 8],
		[2, 16],
		[3, 1],
		[3, 2],
		[3, 4],
		[3, 8],
		[4, 8],
		[4, 16],
		[6, 8],
		[6, 16],
	].flatMap(([color = 0, depth = 8], index) =>
		[false, true].map((interlaced) => ({
			file: `${['gray', '', 'rgb', 'palette', 'grayAlpha', '', 'rgba'][color] ?? ''}${depth}${interlaced ? 'Interlaced' : ''}.png`,
			width: 13,
			height: 11,
			depth,
			color,
			interlaced,
			seed: index * 2 + (interlaced ? 1 : 0) + 1,
		})),
	),
	{
		file: 'tinyInterlaced.png',
		width: 1,
		height: 1,
		depth: 8,
		color: 2,
		interlaced: true,
		seed: 40,
	},
	{
		file: 'smallInterlaced.png',
		width: 3,
		height: 2,
		depth: 2,
		color: 0,
		interlaced: true,
		seed: 41,
	},
	{
		file: 'chunks.png',
		width: 13,
		height: 11,
		depth: 8,
		color: 2,
		interlaced: false,
		seed: 42,
		split: 5,
		extras: true,
	},
	{
		file: 'stored.png',
		width: 13,
		height: 11,
		depth: 8,
		color: 2,
		interlaced: false,
		seed: 43,
		level: 0,
	},
	{
		file: 'fixed.png',
		width: 13,
		height: 11,
		depth: 8,
		color: 2,
		interlaced: false,
		seed: 44,
		strategy: constants.Z_FIXED,
	},
	{
		file: 'grayTransparent.png',
		width: 13,
		height: 11,
		depth: 8,
		color: 0,
		interlaced: false,
		seed: 45,
		transparency: true,
	},
	{
		file: 'rgbTransparent.png',
		width: 13,
		height: 11,
		depth: 16,
		color: 2,
		interlaced: false,
		seed: 46,
		transparency: true,
	},
	{
		file: 'paletteTransparent.png',
		width: 13,
		height: 11,
		depth: 4,
		color: 3,
		interlaced: false,
		seed: 47,
		transparency: true,
	},
	{
		file: 'apple.png',
		width: 13,
		height: 11,
		depth: 8,
		color: 6,
		interlaced: false,
		seed: 48,
		apple: true,
	},
	{
		file: 'trailing.png',
		width: 13,
		height: 11,
		depth: 8,
		color: 2,
		interlaced: false,
		seed: 49,
		trailing: 17,
	},
	{
		file: 'bare.png',
		width: 13,
		height: 11,
		depth: 8,
		color: 2,
		interlaced: false,
		seed: 50,
		bare: true,
	},
	{
		file: 'paletteRange.png',
		width: 13,
		height: 11,
		depth: 2,
		color: 3,
		interlaced: false,
		seed: 51,
		entries: 3,
	},
	{
		file: 'paletteOverlay.png',
		width: 13,
		height: 11,
		depth: 2,
		color: 3,
		interlaced: false,
		seed: 52,
		overlay: true,
	},
])

/** Writes bits into a deflate stream's bytes, the first bit lowest, from a list of bits. */
export function packBits(bits: readonly number[]): Uint8Array {
	return Uint8Array.from({ length: Math.ceil(bits.length / 8) }, (_, byte) =>
		bits.slice(byte * 8, byte * 8 + 8).reduce((sum, bit, index) => sum | (bit << index), 0),
	)
}

/** Lists a Huffman code's bits, most significant first, as deflate stores a code. */
export function listCode(code: number, length: number): readonly number[] {
	return Array.from({ length }, (_, index) => (code >>> (length - 1 - index)) & 1)
}

/** Lists a value's bits, least significant first, as deflate stores a header field or extra bits. */
export function listValue(value: number, length: number): readonly number[] {
	return Array.from({ length }, (_, index) => (value >>> index) & 1)
}

/** Builds the chunks of a small valid 8-bit colour image whose image data is the given zlib stream. */
export function buildBase(stream: Uint8Array, header?: Uint8Array): readonly Chunk[] {
	return [
		{ type: 'IHDR', data: header ?? buildHeader(4, 3, 8, 2, 0) },
		{ type: 'IDAT', data: stream },
		{ type: 'IEND', data: new Uint8Array(0) },
	]
}

/** Holds the zlib stream of the small valid image's rows: three rows of filter 0 and 12 bytes. */
export const BASE_STREAM = deflateSync(new Uint8Array(39))

/** Computes the second zlib header byte that sets a preset dictionary and checks with 0x78. */
export function computeDictionaryFlag(): number {
	return (
		Array.from({ length: 256 }, (_, flag) => flag).find(
			(flag) => (flag & 32) !== 0 && (0x78 * 256 + flag) % 31 === 0,
		) ?? 0
	)
}

/** Lists every malformed fixture with its chunks or its bytes. */
export const REFUSALS: ReadonlyArray<readonly [file: string, bytes: Uint8Array]> = Object.freeze([
	[
		'refuseSignature.png',
		Uint8Array.from(buildFile(buildBase(BASE_STREAM)), (byte, index) => (index === 1 ? 81 : byte)),
	],
	['refuseTruncated.png', buildFile(buildBase(BASE_STREAM)).subarray(0, 8 + 25)],
	[
		'refuseOrder.png',
		buildFile([{ type: 'gAMA', data: Uint8Array.of(0, 0, 177, 143) }, ...buildBase(BASE_STREAM)]),
	],
	[
		'refuseHeaderLength.png',
		buildFile(buildBase(BASE_STREAM, buildHeader(4, 3, 8, 2, 0).subarray(0, 12))),
	],
	[
		'refuseHeaderTwice.png',
		buildFile([{ type: 'IHDR', data: buildHeader(4, 3, 8, 2, 0) }, ...buildBase(BASE_STREAM)]),
	],
	['refuseDepth.png', buildFile(buildBase(BASE_STREAM, buildHeader(4, 3, 3, 0, 0)))],
	['refusePaletteDepth.png', buildFile(buildBase(BASE_STREAM, buildHeader(4, 3, 16, 3, 0)))],
	['refuseColorOdd.png', buildFile(buildBase(BASE_STREAM, buildHeader(4, 3, 8, 1, 0)))],
	['refuseColorLarge.png', buildFile(buildBase(BASE_STREAM, buildHeader(4, 3, 8, 7, 0)))],
	['refuseLowDepthColor.png', buildFile(buildBase(BASE_STREAM, buildHeader(4, 3, 4, 2, 0)))],
	[
		'refuseCompression.png',
		buildFile(
			buildBase(
				BASE_STREAM,
				Uint8Array.from(buildHeader(4, 3, 8, 2, 0), (byte, index) => (index === 10 ? 1 : byte)),
			),
		),
	],
	[
		'refuseFilterMethod.png',
		buildFile(
			buildBase(
				BASE_STREAM,
				Uint8Array.from(buildHeader(4, 3, 8, 2, 0), (byte, index) => (index === 11 ? 1 : byte)),
			),
		),
	],
	['refuseInterlace.png', buildFile(buildBase(BASE_STREAM, buildHeader(4, 3, 8, 2, 2)))],
	['refuseWidth.png', buildFile(buildBase(BASE_STREAM, buildHeader(0, 3, 8, 2, 0)))],
	['refuseDimension.png', buildFile(buildBase(BASE_STREAM, buildHeader(2 ** 24 + 1, 1, 8, 0, 0)))],
	['refuseSamples.png', buildFile(buildBase(BASE_STREAM, buildHeader(2 ** 24, 65, 8, 0, 0)))],
	[
		'refusePaletteLength.png',
		buildFile([
			{ type: 'IHDR', data: buildHeader(4, 3, 8, 3, 0) },
			{ type: 'PLTE', data: new Uint8Array(10) },
			...buildBase(BASE_STREAM).slice(1),
		]),
	],
	[
		'refusePaletteLong.png',
		buildFile([
			{ type: 'IHDR', data: buildHeader(4, 3, 8, 3, 0) },
			{ type: 'PLTE', data: new Uint8Array(771) },
			...buildBase(BASE_STREAM).slice(1),
		]),
	],
	['refusePaletteMissing.png', buildFile(buildBase(BASE_STREAM, buildHeader(4, 3, 8, 3, 0)))],
	[
		'refuseTransparencyLate.png',
		buildFile([
			...buildBase(BASE_STREAM).slice(0, 2),
			{ type: 'tRNS', data: new Uint8Array(6) },
			...buildBase(BASE_STREAM).slice(2),
		]),
	],
	[
		'refuseTransparencyAlpha.png',
		buildFile([
			{ type: 'IHDR', data: buildHeader(4, 3, 8, 6, 0) },
			{ type: 'tRNS', data: new Uint8Array(8) },
			...buildBase(BASE_STREAM).slice(1),
		]),
	],
	[
		'refuseTransparencyLength.png',
		buildFile([
			{ type: 'IHDR', data: buildHeader(4, 3, 8, 0, 0) },
			{ type: 'tRNS', data: new Uint8Array(4) },
			...buildBase(BASE_STREAM).slice(1),
		]),
	],
	[
		'refuseTransparencyPalette.png',
		buildFile([
			{ type: 'IHDR', data: buildHeader(4, 3, 8, 3, 0) },
			{ type: 'PLTE', data: new Uint8Array(6) },
			{ type: 'tRNS', data: new Uint8Array(3) },
			...buildBase(BASE_STREAM).slice(1),
		]),
	],
	[
		'refuseTransparencyEarly.png',
		buildFile([
			{ type: 'IHDR', data: buildHeader(4, 3, 8, 3, 0) },
			{ type: 'tRNS', data: new Uint8Array(1) },
			{ type: 'PLTE', data: new Uint8Array(6) },
			...buildBase(BASE_STREAM).slice(1),
		]),
	],
	[
		'refuseCritical.png',
		buildFile([
			...buildBase(BASE_STREAM).slice(0, 2),
			{ type: 'ABCD', data: new Uint8Array(0) },
			...buildBase(BASE_STREAM).slice(2),
		]),
	],
	[
		'refuseNoData.png',
		buildFile([
			buildBase(BASE_STREAM)[0] ?? { type: 'IHDR', data: new Uint8Array(0) },
			{ type: 'IEND', data: new Uint8Array(0) },
		]),
	],
	['refuseEmptyData.png', buildFile(buildBase(new Uint8Array(0)))],
	[
		'refuseChunkLength.png',
		Uint8Array.from(buildFile(buildBase(BASE_STREAM)), (byte, index) =>
			index === 8 + 25 + 3 ? 200 : byte,
		),
	],
	[
		'refuseZlibCheck.png',
		buildFile(
			buildBase(Uint8Array.from(BASE_STREAM, (byte, index) => (index === 1 ? byte + 1 : byte))),
		),
	],
	[
		'refuseZlibDictionary.png',
		buildFile(
			buildBase(
				Uint8Array.from(BASE_STREAM, (byte, index) =>
					index === 1 ? computeDictionaryFlag() : byte,
				),
			),
		),
	],
	[
		'refuseZlibMethod.png',
		buildFile(buildBase(Uint8Array.of(0x77, (31 - ((0x77 * 256) % 31)) % 31, 1, 0, 0, 0xff, 0xff))),
	],
	['refuseBlockReserved.png', buildFile(buildBase(Uint8Array.of(0x78, 0x01, 0b111)))],
	[
		'refuseStoredLength.png',
		buildFile(buildBase(Uint8Array.of(0x78, 0x01, 1, 39, 0, 0, 0, ...new Uint8Array(39)))),
	],
	[
		'refuseStreamTruncated.png',
		buildFile(
			buildBase(
				deflateSync(
					Uint8Array.from({ length: 39 }, (_, index) => hashValue(9, index) & 255),
				).subarray(0, 12),
			),
		),
	],
	[
		'refuseDistance.png',
		buildFile(
			buildBase(
				joinBytes([
					Uint8Array.of(0x78, 0x01),
					packBits([1, 1, 0, ...listCode(1, 7), ...listCode(0, 5), ...listCode(0, 7)]),
				]),
			),
		),
	],
	[
		'refuseCodeLengths.png',
		buildFile(
			buildBase(
				joinBytes([
					Uint8Array.of(0x78, 0x01),
					packBits([
						1,
						0,
						1,
						...listValue(0, 5),
						...listValue(0, 5),
						...listValue(15, 4),
						...Array.from({ length: 19 }, () => listValue(1, 3)).flat(),
					]),
				]),
			),
		),
	],
	['refuseDataShort.png', buildFile(buildBase(deflateSync(new Uint8Array(38))))],
	[
		'refuseFilterType.png',
		buildFile(
			buildBase(deflateSync(Uint8Array.from({ length: 39 }, (_, index) => (index === 0 ? 5 : 0)))),
		),
	],
])

/**
 * Computes a stream fixture's plain bytes: repeated runs and seeded noise over 16 letters, skewed
 * enough that zlib codes them with dynamic tables at levels above 0.
 */
export function computePlain(seed: number, length: number): Uint8Array {
	return Uint8Array.from(
		{ length },
		(_, index) =>
			97 + ((index % 512 < 400 ? hashValue(seed, index % 300) : hashValue(seed, index)) % 16),
	)
}

/** Lists every deflate stream fixture: its name, the block type its first block holds, and its zlib options. */
export const STREAMS: ReadonlyArray<
	readonly [
		name: string,
		encoding: number,
		raw: boolean,
		length: number,
		options: Readonly<Record<string, number>>,
	]
> = Object.freeze([
	['stored', 0, false, 3000, { level: 0, memLevel: 1 }],
	['fixed', 1, false, 3000, { strategy: constants.Z_FIXED }],
	['dynamic', 2, false, 3000, { level: 9 }],
	['blocks', 2, false, 3000, { level: 6, memLevel: 1 }],
	['empty', 1, false, 0, {}],
	['raw', 2, true, 3000, { level: 9 }],
])

/** Writes every fixture and the manifest. */
export function main(): void {
	const images = IMAGES.map((spec) => {
		const [file, expected] = buildImage(spec)
		writeFileSync(join(DIRECTORY, spec.file), file)
		return {
			file: spec.file,
			width: spec.width,
			height: spec.height,
			samples: Buffer.from(expected).toString('base64'),
		}
	})
	const refusals = REFUSALS.map(([file, bytes]) => {
		writeFileSync(join(DIRECTORY, file), bytes)
		return file
	})
	const streams = STREAMS.map(([name, encoding, raw, length, options]) => {
		const plain = computePlain(encoding + length + name.length, length)
		const packed = raw ? deflateRawSync(plain, options) : deflateSync(plain, options)
		return {
			name,
			encoding,
			raw,
			plain: Buffer.from(plain).toString('base64'),
			packed: packed.toString('base64'),
		}
	})
	writeFileSync(
		join(DIRECTORY, 'manifest.json'),
		`${JSON.stringify({ images, refusals, streams }, undefined, '\t')}\n`,
	)
}

if (
	process.argv[1] !== undefined &&
	realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url))
) {
	main()
}
