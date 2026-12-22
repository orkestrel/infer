import type {
	EvaluationEntry,
	EvaluationLines,
	EvaluationManifest,
	ParityReference,
} from './types.ts'
import { parseJSON } from '@orkestrel/contract'
import { EVALUATION_SCHEMAS } from './constants.ts'
import { isEvaluationManifest, isEvaluationRow, isParityReference } from './validators.ts'

/**
 * Parses an NDJSON text's complete lines, and measures the bytes they fill.
 *
 * @remarks
 * A text cut short by a stopped run ends in a line with no newline; that line is left out, and
 * `length` stops before it, so a writer can cut the file there and append again. Thrown when a
 * complete line is not JSON.
 *
 * @example
 * ```ts
 * parseLines('{"a":1}\n{"a"') // { values: [{ a: 1 }], length: 8 }
 * ```
 */
export function parseLines(text: string): EvaluationLines {
	const end = text.lastIndexOf('\n') + 1
	const complete = text.slice(0, end)
	const values = complete
		.split('\n')
		.filter((line) => line.trim() !== '')
		.map((line, index) => {
			const value = parseJSON(line)
			if (value === undefined) throw new Error(`The line ${index + 1} is not JSON.`)
			return value
		})
	return { values, length: new TextEncoder().encode(complete).length }
}

/**
 * Parses a suite's JSONL rows. Thrown when a line is not a row, when a row holds both a prompt and
 * token ids or neither, or when an id repeats.
 *
 * @example
 * ```ts
 * parseRows('{"id":"r1","prompt":"Hi"}\n', 'g2-dev') // [{ suite: 'g2-dev', row: { id: 'r1', … } }]
 * ```
 */
export function parseRows(text: string, suite: string): readonly EvaluationEntry[] {
	const entries = parseLines(text.endsWith('\n') ? text : `${text}\n`).values.map(
		(value, index) => {
			if (!isEvaluationRow(value)) {
				throw new Error(`The line ${index + 1} of the suite ${suite} is not a row.`)
			}
			if ((value.prompt === undefined) === (value.tokens === undefined)) {
				throw new Error(
					`The row ${value.id} of the suite ${suite} needs a prompt or tokens, not both.`,
				)
			}
			return { suite, row: value }
		},
	)
	const seen = new Set<string>()
	for (const { row } of entries) {
		if (seen.has(row.id)) throw new Error(`The row ${row.id} repeats in the suite ${suite}.`)
		seen.add(row.id)
	}
	return entries
}

/** Parses a manifest. Thrown when the text is not one, or names another schema.
 * @example parseManifest(text).arms.length // 4
 */
export function parseManifest(text: string): EvaluationManifest {
	const value = parseJSON(text)
	if (!isEvaluationManifest(value) || value.schema !== EVALUATION_SCHEMAS.manifest) {
		throw new Error(`The manifest is not an ${EVALUATION_SCHEMAS.manifest} document.`)
	}
	return value
}

/** Parses a reference document. Thrown when the text is not one, or names another schema.
 * @example parseReference(text).windows.length // 32
 */
export function parseReference(text: string): ParityReference {
	const value = parseJSON(text)
	if (!isParityReference(value) || value.schema !== EVALUATION_SCHEMAS.reference) {
		throw new Error(`The reference is not an ${EVALUATION_SCHEMAS.reference} document.`)
	}
	return value
}
