import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

/** Holds the pinned SmolLM2-135M files the service project reads, as text or bytes. */
export interface ModelFiles {
	/** Holds `model.safetensors`. */
	readonly weights: Uint8Array
	/** Holds `tokenizer.json`. */
	readonly tokenizer: string
	/** Holds `config.json`. */
	readonly config: string
	/** Holds `README.md`, the real text the tokenizer proof round-trips. */
	readonly readme: string
}

/** Holds the workspace root, which this module sits one directory below. */
export const WORKSPACE_ROOT = fileURLToPath(new URL('..', import.meta.url))

/** Holds the git-ignored directory of SmolLM2-135M at Hugging Face commit `93efa2f`. */
export const MODEL_ROOT = join(WORKSPACE_ROOT, 'tmp', 'ref', 'smollm2-135m')

/** Holds the SHA-256 of `model.safetensors` at commit `93efa2f`. */
export const MODEL_DIGEST = '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'

/** Lists the model files the service project needs. */
export const MODEL_FILES: readonly string[] = Object.freeze([
	'model.safetensors',
	'tokenizer.json',
	'tokenizer_config.json',
	'config.json',
	'README.md',
])

/**
 * Computes a file's SHA-256 as lowercase hexadecimal.
 *
 * @param path - The file's path
 * @returns The digest
 */
export async function digestFile(path: string): Promise<string> {
	return createHash('sha256')
		.update(await readFile(path))
		.digest('hex')
}

/**
 * Lists the model files missing from a model directory.
 *
 * @param root - The model directory
 * @returns The missing file names, in `MODEL_FILES` order
 */
export function findMissingModelFiles(root: string): readonly string[] {
	return MODEL_FILES.filter((name) => !existsSync(join(root, name)))
}

/**
 * Throws a loud error unless the pinned model sits in a directory with the pinned weights digest.
 *
 * @param root - The model directory. Default: `MODEL_ROOT`
 */
export async function requireModel(root: string = MODEL_ROOT): Promise<void> {
	const missing = findMissingModelFiles(root)
	if (missing.length > 0) {
		throw new Error(
			`The service project needs SmolLM2-135M at Hugging Face commit 93efa2f in ${root}; it lacks ${missing.join(', ')}. Download HuggingFaceTB/SmolLM2-135M at that commit into that directory.`,
		)
	}
	const digest = await digestFile(join(root, 'model.safetensors'))
	if (digest !== MODEL_DIGEST) {
		throw new Error(
			`The model.safetensors in ${root} has SHA-256 ${digest}; the service project pins ${MODEL_DIGEST}, commit 93efa2f.`,
		)
	}
}

/**
 * Reads the pinned model's files, the weights as a plain byte array.
 *
 * @param root - The model directory. Default: `MODEL_ROOT`
 * @returns The files
 */
export async function readModelFiles(root: string = MODEL_ROOT): Promise<ModelFiles> {
	const weights = await readFile(join(root, 'model.safetensors'))
	return {
		weights: new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength),
		tokenizer: await readFile(join(root, 'tokenizer.json'), 'utf8'),
		config: await readFile(join(root, 'config.json'), 'utf8'),
		readme: await readFile(join(root, 'README.md'), 'utf8'),
	}
}
