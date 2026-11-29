// Builds compressed blocks and reference bytes by hand for the rule's controls.
import { GGUF_BLOCKS } from '@src/core'
import type { DecodeFormat } from './rule.js'

/**
 * Builds one zeroed block of a format with little-endian 16-bit words written at byte offsets. A word
 * below 256 sets its one byte and leaves the next zero.
 */
export function buildDecodeBlock(
	format: DecodeFormat,
	words: ReadonlyArray<readonly [offset: number, word: number]>,
): Uint8Array<ArrayBuffer> {
	const block = new Uint8Array(GGUF_BLOCKS[format].bytes)
	for (const [offset, word] of words) {
		block[offset] = (block[offset] ?? 0) | (word & 0xff)
		if (word > 0xff) block[offset + 1] = (block[offset + 1] ?? 0) | (word >> 8)
	}
	return block
}

/** Builds the bytes of an `F32` reference of zeros with values set at element indexes. */
export function buildDecodeReference(
	length: number,
	values: ReadonlyArray<readonly [index: number, value: number]>,
): Uint8Array<ArrayBuffer> {
	const named = new Map(values)
	const reference = Float32Array.from({ length }, (_, index) => named.get(index) ?? 0)
	return new Uint8Array(reference.buffer)
}
