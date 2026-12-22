import { appendFileSync, existsSync, mkdirSync, readFileSync, truncateSync } from 'node:fs'
import { dirname } from 'node:path'
import { parseLines } from '../parsers.ts'

/**
 * Keeps a run's output as NDJSON that a later slice resumes.
 *
 * @remarks
 * `read` returns every complete line and cuts off a last line a stopped run left without its
 * newline, so the next `append` starts on a fresh line. Each `append` writes one whole line in one
 * call, so a stop leaves at most one partial line.
 *
 * @example
 * ```ts
 * const journal = new EvaluationJournal('tmp/run/records.ndjson')
 * const kept = journal.read()
 * journal.append({ schema: 'orkestrel.evaluation-record/v1' })
 * ```
 */
export class EvaluationJournal {
	readonly #path: string

	/**
	 * Creates a journal over a file, which need not exist yet.
	 *
	 * @param path - The NDJSON file
	 */
	constructor(path: string) {
		this.#path = path
	}

	/** Returns the values of the file's complete lines, cutting off a partial last line. */
	read(): readonly unknown[] {
		if (!existsSync(this.#path)) return []
		const bytes = readFileSync(this.#path)
		const lines = parseLines(bytes.toString('utf8'))
		if (lines.length < bytes.length) truncateSync(this.#path, lines.length)
		return lines.values
	}

	/** Appends one value as one line. */
	append(value: unknown): void {
		mkdirSync(dirname(this.#path), { recursive: true })
		appendFileSync(this.#path, `${JSON.stringify(value)}\n`)
	}
}
