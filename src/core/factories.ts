import type { ExecutorInterface, GGUFValue, ThreadHostInterface } from './types.js'
import { keyOf } from '@orkestrel/contract'
import { GGUF_KEYS, TOKEN_TYPES, TOKENIZER_PATTERNS } from './constants.js'
import { LearnError } from './errors.js'
import {
	readMetadataBoolean,
	readMetadataInteger,
	readMetadataIntegers,
	readMetadataString,
	readMetadataStrings,
	renderQuoted,
	requireMetadata,
} from './helpers.js'
import { SerialExecutor } from './executors/SerialExecutor.js'
import { ThreadExecutor } from './executors/ThreadExecutor.js'
import { Tokenizer } from './tokenizers/Tokenizer.js'

/**
 * Creates the tokenizer a GGUF base file's `tokenizer.ggml.*` metadata defines.
 *
 * @remarks
 * Base metadata is foreign, so only the tokenizer keys are read: `tokenizer.ggml.model` is `gpt2`,
 * `tokenizer.ggml.pre` names an entry of `TOKENIZER_PATTERNS`, `tokenizer.ggml.tokens` and
 * `tokenizer.ggml.merges` are string arrays, and `tokenizer.ggml.token_type`, when present, is an
 * integer array; absent, every token is `normal`. When `tokenizer.ggml.add_bos_token` is `true`, the
 * `tokenizer.ggml.bos_token_id` is prepended to every encoding. Thrown with the `FORMAT` code when a
 * key is missing, holds another encoding or an unread value, or the vocabulary fails
 * `checkVocabulary`.
 *
 * @param metadata - The base file's metadata
 * @returns The tokenizer
 *
 * @example
 * ```ts
 * const tokenizer = createTokenizer((await readGGUF(source)).metadata)
 * tokenizer.decode(tokenizer.encode('Hello')) // 'Hello'
 * ```
 */
export function createTokenizer(metadata: ReadonlyMap<string, GGUFValue>): Tokenizer {
	const model = requireMetadata(readMetadataString(metadata, GGUF_KEYS.model), GGUF_KEYS.model)
	if (model !== 'gpt2') {
		throw new LearnError(
			`The tokenizer model is ${renderQuoted(model)}; the runtime reads the byte-level BPE model "gpt2".`,
			{ code: 'FORMAT', context: { key: GGUF_KEYS.model } },
		)
	}
	const pre = requireMetadata(readMetadataString(metadata, GGUF_KEYS.pre), GGUF_KEYS.pre)
	if (!keyOf(TOKENIZER_PATTERNS)(pre)) {
		throw new LearnError(
			`The pre-tokenizer is ${renderQuoted(pre)}; the runtime reads ${Object.keys(
				TOKENIZER_PATTERNS,
			)
				.map((name) => JSON.stringify(name))
				.join(' and ')}.`,
			{ code: 'FORMAT', context: { key: GGUF_KEYS.pre } },
		)
	}
	const tokens = requireMetadata(readMetadataStrings(metadata, GGUF_KEYS.tokens), GGUF_KEYS.tokens)
	const types =
		readMetadataIntegers(metadata, GGUF_KEYS.types) ?? tokens.map(() => TOKEN_TYPES.normal)
	const merges = requireMetadata(readMetadataStrings(metadata, GGUF_KEYS.merges), GGUF_KEYS.merges)
	const begin =
		readMetadataBoolean(metadata, GGUF_KEYS.prepend) === true
			? requireMetadata(readMetadataInteger(metadata, GGUF_KEYS.begin), GGUF_KEYS.begin)
			: undefined
	return new Tokenizer(tokens, types, merges, TOKENIZER_PATTERNS[pre], begin)
}

/**
 * Creates an executor that runs the forward's kernels on the calling thread alone.
 *
 * @example
 * ```ts
 * const executor = createSerialExecutor()
 * executor.shared // false
 * ```
 */
export function createSerialExecutor(): ExecutorInterface {
	return new SerialExecutor()
}

/**
 * Creates an executor that runs the forward's kernels across a thread host's workers, and owns that
 * host.
 *
 * @remarks
 * Throws with the `HOST` code where the host withholds `SharedArrayBuffer`.
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(createNodeThreadHost({ size: 15 }))
 * executor.shared // true
 * ```
 */
export function createThreadExecutor(host: ThreadHostInterface): ExecutorInterface {
	return new ThreadExecutor(host)
}
