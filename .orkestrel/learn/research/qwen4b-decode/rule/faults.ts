// The faults the decoder check plants in memory, each a copy of the bytes it reads.
import type { GGUFHeader } from '@src/core'
import { GGUF_BLOCKS, computeTensorBytes, widenTensor } from '@src/core'
import { flipScales } from '../../../tests/setup.js'
import {
	STUDY_FAULT_REGIONS,
	STUDY_QWEN4B_TENSOR,
	flipStudyScales,
	swapStudyByte,
} from '../../../tests/setupStudy.js'

/** Names a fault planted in one block: a nibble swap by the block's format, or a `Q8_0` scale flip. */
export type DecodeFault = 'nibble' | 'q5' | 'ql' | 'scale'

/** Holds the format each fault plants in. */
export const DECODE_FAULT_FORMATS = Object.freeze({
	nibble: 'Q4_K',
	q5: 'Q5_0',
	ql: 'Q6_K',
	scale: 'Q8_0',
} as const)

/** Holds the bytes of a block each nibble swap takes: the `qs` or `ql` bytes. */
export const DECODE_FAULT_REGIONS = Object.freeze({
	nibble: STUDY_FAULT_REGIONS.nibble,
	q5: Object.freeze({ offset: 6, length: 16 }),
	ql: STUDY_FAULT_REGIONS.ql,
})

/**
 * Copies a file's bytes with one fault in one block of one tensor: the nibbles of every byte of the
 * block's `DECODE_FAULT_REGIONS` region swapped, or bit 14 of the block's scale flipped.
 *
 * @throws Thrown when the tensor is absent or in another format, or the fault changes no decoded value.
 */
export function plantDecodeFault(
	bytes: Uint8Array,
	header: GGUFHeader,
	name: string,
	block: number,
	fault: DecodeFault,
): Uint8Array<ArrayBuffer> {
	const tensor = header.tensors.find((entry) => entry.name === name)
	if (tensor === undefined || tensor.format !== DECODE_FAULT_FORMATS[fault])
		throw new Error(`${name} is absent or not ${DECODE_FAULT_FORMATS[fault]}`)
	const size = GGUF_BLOCKS[tensor.format].bytes
	if (block < 0 || (block + 1) * size > computeTensorBytes(tensor))
		throw new Error(`${name} holds no block ${block}`)
	const start = header.offset + tensor.offset + block * size
	const copy =
		fault === 'scale'
			? flipScales(bytes, [start], 14)
			: plantDecodeSwap(
					bytes,
					start + DECODE_FAULT_REGIONS[fault].offset,
					DECODE_FAULT_REGIONS[fault].length,
				)
	const before = widenTensor(bytes.subarray(start, start + size), tensor.format)
	const after = widenTensor(copy.subarray(start, start + size), tensor.format)
	if (before.every((value, index) => value === after[index]))
		throw new Error(`The ${fault} fault changes no value of ${name}'s block ${block}`)
	return copy
}

/** Copies bytes with the two nibbles of each byte of one run swapped. */
export function plantDecodeSwap(
	bytes: Uint8Array,
	start: number,
	length: number,
): Uint8Array<ArrayBuffer> {
	const copy = new Uint8Array(bytes)
	copy.set(bytes.subarray(start, start + length).map(swapStudyByte), start)
	return copy
}

/**
 * Copies the data of the 4B file's `STUDY_QWEN4B_TENSOR` with the exponent flipped in every block's
 * scale, through the committed planter. For the 4B read; unrun.
 *
 * @param data - The tensor's bytes alone.
 * @throws Thrown as `flipStudyScales` states.
 */
export function plantDecodeFlip(data: Uint8Array, header: GGUFHeader): Uint8Array<ArrayBuffer> {
	const tensor = header.tensors.find((entry) => entry.name === STUDY_QWEN4B_TENSOR)
	if (tensor === undefined || data.length !== computeTensorBytes(tensor))
		throw new Error(`The data is not ${STUDY_QWEN4B_TENSOR}'s`)
	return flipStudyScales(
		data,
		{ ...header, offset: 0, tensors: [{ ...tensor, offset: 0 }] },
		STUDY_QWEN4B_TENSOR,
	).bytes
}
