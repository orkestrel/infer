// Reads one control's record and rules whether the fault was flagged in exactly its place.
import type { DecodeRowRecord } from './book.js'
import {
	arrayOf,
	isBoolean,
	isFiniteNumber,
	isRecord,
	isString,
	parseJSON,
} from '@orkestrel/contract'

/**
 * Rules one control: the clean tensor fails no element and reads as its row of the rows file, the
 * kernel arm's honest read passes and its mismatched read fails, and the planted tensor fails in its
 * planted block alone, or, for the flip, which plants in every block, in the planted tensor.
 *
 * @throws Thrown, refusing a verdict, when the record is malformed or names no row of the rows file.
 */
export function readDecodeControl(fault: string, text: string, rows: readonly DecodeRowRecord[]) {
	const record = parseJSON(text)
	if (!isRecord(record)) throw new Error(`Refused: the ${fault} control is no record`)
	const { tensor, block, blocks, clean, planted, kernel } = record
	if (
		!isString(tensor) ||
		!isFiniteNumber(blocks) ||
		!isRecord(clean) ||
		!isRecord(planted) ||
		!isFiniteNumber(planted.failed) ||
		!arrayOf(isFiniteNumber)(planted.blocks) ||
		!isRecord(kernel) ||
		!isRecord(kernel.honest) ||
		!isRecord(kernel.control) ||
		!isBoolean(kernel.honest.passed) ||
		!isBoolean(kernel.control.passed)
	)
		throw new Error(`Refused: the ${fault} control holds other members`)
	const row = rows.find((entry) => entry.name === tensor)
	if (row === undefined) throw new Error(`Refused: the rows file holds no ${tensor}`)
	const failing = planted.blocks
	const placed =
		fault === 'flip'
			? planted.failed > 0
			: isFiniteNumber(block) && failing.length === 1 && failing[0] === block
	const held =
		row.tally.failed === 0 &&
		clean.failed === 0 &&
		clean.ratio === row.tally.ratio &&
		clean.ends === row.tally.ends &&
		placed &&
		kernel.honest.passed &&
		!kernel.control.passed
	return {
		fault,
		tensor,
		block: isFiniteNumber(block) ? block : undefined,
		blocks,
		failing: failing.length,
		failed: planted.failed,
		held,
	}
}
