// Reads one planted fault on the 4B file: the clean and planted tensor by the committed rule, the
// bytes the planted copy changes, and the kernel arm on one row, honest on the clean and the planted
// bytes and, as its control, with the kernel reading the clean row while the decoded side reads the
// planted row.
import type { Architecture, GGUFTensor } from '@src/core'
import type { DecodeFormat, ReferenceFormat } from './rule.js'
import { GGUF_BLOCKS, computeElements } from '@src/core'
import { buildDecodeActivations, readDecodeRow } from './files.js'
import { readDecodeProduct, readDecodeTensor } from './rule.js'

/** Holds what one planted fault is read over. */
export interface DecodePlanting {
	readonly architecture: Architecture
	readonly tensor: GGUFTensor
	readonly format: DecodeFormat
	readonly data: Uint8Array
	readonly copy: Uint8Array
	readonly reference: Uint8Array
	readonly precision: ReferenceFormat
	/** Holds the row the kernel arm reads. */
	readonly row: number
}

/** Reads which bytes a copy changes: their count, and the first and last changed offsets. */
export function scanDecodeChange(data: Uint8Array, copy: Uint8Array) {
	if (data.length !== copy.length || data.length === 0)
		throw new Error('Refused: a planted copy holds another length')
	return {
		count: copy.reduce((count, value, index) => count + (value === data[index] ? 0 : 1), 0),
		first: copy.findIndex((value, index) => value !== data[index]),
		last: copy.findLastIndex((value, index) => value !== data[index]),
	}
}

/** Reads one planted fault by both arms. */
export function readDecodePlanting(planting: DecodePlanting) {
	const { architecture, tensor, format, data, copy, reference, precision, row } = planting
	const columns = tensor.dimensions[0] ?? 0
	const input = buildDecodeActivations(columns, 0xc0)
	const original = readDecodeRow(tensor, data, row)
	const changed = readDecodeRow(tensor, copy, row)
	return {
		tensor: tensor.name,
		format,
		dimensions: tensor.dimensions,
		blocks: computeElements(tensor.dimensions) / GGUF_BLOCKS[format].elements,
		change: scanDecodeChange(data, copy),
		clean: readDecodeTensor(tensor, data, reference, precision),
		planted: readDecodeTensor(tensor, copy, reference, precision),
		row,
		kernel: {
			honest: readDecodeProduct(architecture, format, original, input),
			planted: readDecodeProduct(architecture, format, changed, input),
			control: readDecodeProduct(architecture, format, original, input, changed),
		},
	}
}
