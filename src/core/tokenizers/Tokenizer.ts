import type { TokenizerInterface } from '../types.js'
import { TOKEN_TYPES, UTF8_ENCODER } from '../constants.js'
import { LearnError } from '../errors.js'
import {
	buildByteTable,
	checkVocabulary,
	concatBytes,
	escapePattern,
	mergeSymbols,
	splitPieces,
} from '../helpers.js'

/**
 * Encodes text into token ids and decodes token ids into text with a byte-level BPE vocabulary, as a
 * GGUF base file's `tokenizer.ggml.*` metadata defines it.
 *
 * @remarks
 * Encoding splits every `control` and `defined` token out of the text first, longest first at each
 * position, and emits its id. It splits the rest by `patterns` in order, maps each piece's UTF-8 bytes
 * to GPT-2's byte-level alphabet, merges each piece by the merge ranks, and emits each symbol's id.
 * It prepends `begin` when given. Decoding writes each `control` and `defined` token as its text and
 * every other token through the byte-level alphabet, then decodes the bytes as UTF-8, replacing a
 * malformed sequence. Thrown with the `FORMAT` code at construction as `checkVocabulary` states.
 *
 * @example
 * ```ts
 * const tokenizer = createTokenizer(header.metadata)
 * tokenizer.decode(tokenizer.encode('Refund my order')) // 'Refund my order'
 * ```
 */
export class Tokenizer implements TokenizerInterface {
	readonly #tokens: readonly string[]
	readonly #ids: ReadonlyMap<string, number>
	readonly #ranks: ReadonlyMap<string, number>
	readonly #patterns: readonly RegExp[]
	readonly #specials: ReadonlySet<number>
	readonly #split: RegExp | undefined
	readonly #bytes: readonly string[]
	readonly #values: ReadonlyMap<string, number>
	readonly #begin: number | undefined

	/**
	 * Creates a tokenizer over a byte-level BPE vocabulary.
	 *
	 * @param tokens - The tokens, by id
	 * @param types - Each token's `TOKEN_TYPES` value, by id
	 * @param merges - The merges, each as `"a b"`, in rank order
	 * @param patterns - The global patterns that split text into pieces, in order
	 * @param begin - The id to prepend to every encoding, if any
	 */
	constructor(
		tokens: readonly string[],
		types: readonly number[],
		merges: readonly string[],
		patterns: readonly RegExp[],
		begin?: number,
	) {
		checkVocabulary(tokens, types, merges, begin)
		const specials = types.flatMap((type, id) =>
			type === TOKEN_TYPES.control || type === TOKEN_TYPES.defined ? [id] : [],
		)
		const texts = specials
			.map((id) => tokens[id] ?? '')
			.filter((token) => token.length > 0)
			.toSorted((one, two) => two.length - one.length)
		this.#tokens = [...tokens]
		this.#ids = new Map(tokens.map((token, id) => [token, id]))
		this.#ranks = new Map(merges.map((merge, rank) => [merge, rank]))
		this.#patterns = [...patterns]
		this.#specials = new Set(specials)
		this.#split =
			texts.length === 0
				? undefined
				: new RegExp(`(${texts.map((token) => escapePattern(token)).join('|')})`, 'u')
		this.#bytes = buildByteTable()
		this.#values = new Map(this.#bytes.map((character, byte) => [character, byte]))
		this.#begin = begin
	}

	encode(text: string): readonly number[] {
		const parts = this.#split === undefined ? [text] : text.split(this.#split)
		const ids = parts.flatMap((part, index) =>
			index % 2 === 1 ? [this.#readId(part)] : this.#encodeText(part),
		)
		return this.#begin === undefined ? ids : [this.#begin, ...ids]
	}

	decode(tokens: readonly number[]): string {
		return new TextDecoder().decode(concatBytes(tokens.map((id) => this.#readBytes(id))))
	}

	// Splits text by each pattern in turn, then encodes each piece.
	#encodeText(text: string): readonly number[] {
		const pieces = this.#patterns.reduce<readonly string[]>(
			(current, pattern) => current.flatMap((piece) => splitPieces(piece, pattern)),
			text.length === 0 ? [] : [text],
		)
		return pieces.flatMap((piece) =>
			mergeSymbols(
				Array.from(UTF8_ENCODER.encode(piece), (byte) => this.#bytes[byte] ?? ''),
				this.#ranks,
			).map((symbol) => this.#readId(symbol)),
		)
	}

	#readId(token: string): number {
		const id = this.#ids.get(token)
		if (id !== undefined) return id
		throw new LearnError(`The vocabulary holds no token ${JSON.stringify(token)}.`, {
			code: 'FORMAT',
			context: { token },
		})
	}

	#readBytes(id: number): Uint8Array {
		const token = Number.isInteger(id) ? this.#tokens[id] : undefined
		if (token === undefined) {
			throw new LearnError(
				`Token id ${String(id)} is outside the vocabulary of ${this.#tokens.length} tokens.`,
				{ code: 'ARGUMENT', context: { id, size: this.#tokens.length } },
			)
		}
		if (this.#specials.has(id)) return UTF8_ENCODER.encode(token)
		return concatBytes(
			Array.from(token, (character) => {
				const byte = this.#values.get(character)
				return byte === undefined ? UTF8_ENCODER.encode(character) : Uint8Array.of(byte)
			}),
		)
	}
}
