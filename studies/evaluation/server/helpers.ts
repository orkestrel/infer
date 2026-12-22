import type { EvaluationFile } from '../types.ts'
import { createHash } from 'node:crypto'
import { createReadStream, readFileSync } from 'node:fs'
import { isAbsolute, resolve } from 'node:path'
import { matchesSealedPath } from '../helpers.ts'

/** Resolves a file a document names against the document's directory. Thrown on a sealed path.
 * @example resolveEvaluationPath('tmp/eval', { path: 'rows.jsonl', sha256 }) // 'C:\\…\\tmp\\eval\\rows.jsonl'
 */
export function resolveEvaluationPath(
	directory: string,
	file: Pick<EvaluationFile, 'path'>,
): string {
	const path = isAbsolute(file.path) ? file.path : resolve(directory, file.path)
	if (matchesSealedPath(path)) throw new Error(`The path ${file.path} names sealed material.`)
	return path
}

/** Computes the lowercase hexadecimal SHA-256 digest of a file, reading it in pieces.
 * @example await digestFile('model.gguf') // 'e3b0c442…'
 */
export async function digestFile(path: string): Promise<string> {
	if (matchesSealedPath(path)) throw new Error(`The path ${path} names sealed material.`)
	const hash = createHash('sha256')
	for await (const piece of createReadStream(path)) {
		if (piece instanceof Uint8Array) hash.update(piece)
	}
	return hash.digest('hex')
}

/** Reads a file whose digest a document declares. Thrown when its bytes digest to another value.
 * @example readVerifiedFile('rows.jsonl', sha256).length // 4096
 */
export function readVerifiedFile(path: string, sha256: string): Buffer {
	if (matchesSealedPath(path)) throw new Error(`The path ${path} names sealed material.`)
	const bytes = readFileSync(path)
	const digest = createHash('sha256').update(bytes).digest('hex')
	if (digest !== sha256) {
		throw new Error(`The file ${path} digests to ${digest}; the document declares ${sha256}.`)
	}
	return bytes
}

/** Checks a file's digest without holding it whole. Thrown when it digests to another value.
 * @example await verifyFile('model.gguf', sha256)
 */
export async function verifyFile(path: string, sha256: string): Promise<void> {
	const digest = await digestFile(path)
	if (digest !== sha256) {
		throw new Error(`The file ${path} digests to ${digest}; the document declares ${sha256}.`)
	}
}

/** Reads a command line's `--name value` options; a bare `--name` reads as `true`.
 * @example readOptions(['--out', 'a.ndjson', '--verdict']) // Map { 'out' => 'a.ndjson', 'verdict' => 'true' }
 */
export function readOptions(argv: readonly string[]): ReadonlyMap<string, string> {
	const stray = argv.find(
		(value, index) => !value.startsWith('--') && argv[index - 1]?.startsWith('--') !== true,
	)
	if (stray !== undefined) throw new Error(`The argument ${stray} is not an option.`)
	return new Map(
		argv.flatMap((flag, index) => {
			if (!flag.startsWith('--')) return []
			const next = argv[index + 1]
			const value = next === undefined || next.startsWith('--') ? 'true' : next
			return [[flag.slice(2), value] satisfies [string, string]]
		}),
	)
}
