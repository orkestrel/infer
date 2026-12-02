// Authored PNG images for the s1-sets image set: a few drawn scenes and a PNG writer for the colour
// types, bit depth, and interlace the set varies. Every pixel is a pure function of its position and
// the scene's size, so a redraw writes the same bytes on the same Node release.
import { crc32, deflateSync } from 'node:zlib'

/** Names a PNG layout the set writes. */
export type PNGLayout = 'rgb' | 'rgba' | 'gray' | 'palette' | 'interlaced' | 'deep'

/** Names a drawn scene. */
export type Scene = 'disc' | 'bars' | 'checker' | 'tower' | 'field' | 'rings'

/** Holds one pixel's red, green, and blue levels. */
export type Colour = readonly [number, number, number]

export const SIGNATURE = Object.freeze([137, 80, 78, 71, 13, 10, 26, 10])

// The six levels a channel takes in a palette image, so every scene's palette holds at most 216.
export const PALETTE_STEP = 51

export const ADAM7: ReadonlyArray<readonly [number, number, number, number]> = Object.freeze([
	[0, 0, 8, 8],
	[4, 0, 8, 8],
	[0, 4, 4, 8],
	[2, 0, 4, 4],
	[0, 2, 2, 4],
	[1, 0, 2, 2],
	[0, 1, 1, 2],
])

export function drawPixel(scene: Scene, x: number, y: number, width: number, height: number): Colour {
	const u = x / width
	const v = y / height
	if (scene === 'disc') {
		const inside = (x - width / 2) ** 2 + (y - height / 2) ** 2 < (Math.min(width, height) / 3) ** 2
		return inside ? [220, 30, 40] : [30, 70, Math.round(140 + 90 * v)]
	}
	if (scene === 'bars') {
		const bar = Math.min(2, Math.floor(u * 3))
		const striped = (x >> 1) % 2 === 0 && v > 0.7
		if (striped) return [20, 20, 20]
		return bar === 0 ? [30, 160, 60] : bar === 1 ? [245, 245, 245] : [230, 150, 20]
	}
	if (scene === 'checker') {
		const cell = Math.max(8, Math.floor(Math.min(width, height) / 8))
		const dark = (Math.floor(x / cell) + Math.floor(y / cell)) % 2 === 0
		return dark ? [25, 25, 30] : [235, 225, 200]
	}
	if (scene === 'tower') {
		const body = u > 0.38 && u < 0.62 && v > 0.25
		const roof = v > 0.12 && v <= 0.25 && Math.abs(u - 0.5) < (v - 0.12) * 1.2
		const window = body && (x % 24 < 12) !== (y % 24 < 12) && u > 0.42 && u < 0.58 && v > 0.35
		if (roof) return [150, 40, 30]
		if (window) return [250, 220, 90]
		if (body) return [110, 110, 120]
		if (v > 0.85) return [60, 120, 50]
		return [Math.round(150 + 90 * v), Math.round(190 + 40 * v), 245]
	}
	if (scene === 'field') {
		const sun = (x - width * 0.78) ** 2 + (y - height * 0.22) ** 2 < (Math.min(width, height) / 9) ** 2
		if (sun) return [255, 220, 40]
		if (v < 0.55) return [120, Math.round(180 + 60 * v), 250]
		const furrow = Math.floor(u * 40 + v * 14) % 2 === 0
		return furrow ? [90, 150, 50] : [130, 105, 55]
	}
	const radius = Math.sqrt((x - width / 2) ** 2 + (y - height / 2) ** 2)
	const band = Math.floor(radius / Math.max(6, Math.min(width, height) / 12)) % 3
	return band === 0 ? [200, 40, 160] : band === 1 ? [250, 250, 250] : [20, 130, 170]
}

export function writeChunk(type: string, data: Uint8Array): Buffer {
	const body = Buffer.concat([Buffer.from(type, 'latin1'), data])
	const chunk = Buffer.alloc(body.length + 8)
	chunk.writeUInt32BE(data.length, 0)
	body.copy(chunk, 4)
	chunk.writeUInt32BE(crc32(body), body.length + 4)
	return chunk
}

export function predictByte(filter: number, left: number, up: number, corner: number): number {
	if (filter === 1) return left
	if (filter === 2) return up
	if (filter === 3) return (left + up) >> 1
	if (filter !== 4) return 0
	const guess = left + up - corner
	const a = Math.abs(guess - left)
	const b = Math.abs(guess - up)
	const c = Math.abs(guess - corner)
	return a <= b && a <= c ? left : b <= c ? up : corner
}

// Filters each scanline with the filter its row number selects, cycling through all five.
export function filterRows(rows: readonly Buffer[], stride: number): Buffer {
	return Buffer.concat(
		rows.map((row, y) => {
			const filter = y % 5
			const previous = rows[y - 1]
			const out = Buffer.alloc(row.length + 1)
			out[0] = filter
			for (let index = 0; index < row.length; index++) {
				const left = index >= stride ? (row[index - stride] ?? 0) : 0
				const up = previous?.[index] ?? 0
				const corner = index >= stride ? (previous?.[index - stride] ?? 0) : 0
				out[index + 1] = ((row[index] ?? 0) - predictByte(filter, left, up, corner)) & 255
			}
			return out
		}),
	)
}

export function readSamples(layout: PNGLayout, colour: Colour, x: number): readonly number[] {
	const [red, green, blue] = colour
	if (layout === 'rgba') return [red, green, blue, 128 + (x % 128)]
	if (layout === 'gray') return [Math.round((red * 299 + green * 587 + blue * 114) / 1000)]
	if (layout === 'palette')
		return [
			Math.round(red / PALETTE_STEP) * 36 +
				Math.round(green / PALETTE_STEP) * 6 +
				Math.round(blue / PALETTE_STEP),
		]
	// A 16-bit sample's low byte differs from its high byte, so a decoder that rounds reads apart
	// from one that keeps the high byte.
	if (layout === 'deep') return [red, 255 - red, green, 255 - green, blue, 255 - blue]
	return [red, green, blue]
}

export function encodePNG(scene: Scene, width: number, height: number, layout: PNGLayout): Buffer {
	const header = Buffer.alloc(13)
	header.writeUInt32BE(width, 0)
	header.writeUInt32BE(height, 4)
	header[8] = layout === 'deep' ? 16 : 8
	header[9] = layout === 'rgba' ? 6 : layout === 'gray' ? 0 : layout === 'palette' ? 3 : 2
	header[12] = layout === 'interlaced' ? 1 : 0
	const stride = readSamples(layout, [0, 0, 0], 0).length
	const passes = layout === 'interlaced' ? ADAM7 : [[0, 0, 1, 1] as const]
	const scanlines = passes.map(([left, top, stepX, stepY]) => {
		const columns = Math.max(0, Math.ceil((width - left) / stepX))
		const lines = Math.max(0, Math.ceil((height - top) / stepY))
		if (columns === 0 || lines === 0) return Buffer.alloc(0)
		const rows = Array.from({ length: lines }, (_, line) => {
			const row = Buffer.alloc(columns * stride)
			for (let column = 0; column < columns; column++) {
				const x = left + column * stepX
				row.set(
					readSamples(layout, drawPixel(scene, x, top + line * stepY, width, height), x),
					column * stride,
				)
			}
			return row
		})
		return filterRows(rows, stride)
	})
	const palette = Buffer.from(
		Array.from({ length: 216 }, (_, index) => [
			Math.floor(index / 36) * PALETTE_STEP,
			(Math.floor(index / 6) % 6) * PALETTE_STEP,
			(index % 6) * PALETTE_STEP,
		]).flat(),
	)
	return Buffer.concat([
		Buffer.from(SIGNATURE),
		writeChunk('IHDR', header),
		...(layout === 'palette' ? [writeChunk('PLTE', palette)] : []),
		writeChunk('IDAT', deflateSync(Buffer.concat(scanlines), { level: 9 })),
		writeChunk('IEND', Buffer.alloc(0)),
	])
}
