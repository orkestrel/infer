import type { TokenizerInterface } from '../types.js'
import { TOKEN_TYPES, UTF8_ENCODER } from '../constants.js'
import { LearnError } from '../errors.js'
import {
	buildByteTable,
	checkVocabulary,
	collectEndTokens,
	joinBytes,
	escapePattern,
	renderQuoted,
	splitPieces,
} from '../helpers.js'
import { WordMerge } from './WordMerge.js'

/**
 * Encodes text into token ids and decodes token ids into text with a byte-level BPE vocabulary, as a
 * GGUF base file's `tokenizer.ggml.*` metadata defines it.
 *
 * @remarks
 * Encoding splits every `control` and `defined` token out of the text first, longest first at each
 * position, and emits its id. It splits the rest by `patterns` in order, maps each piece's UTF-8 bytes
 * to GPT-2's byte-level alphabet, merges each piece by the merge ranks through a `WordMerge`, and
 * emits each symbol's id. It prepends `begin` when `prepend` is `true`. Decoding writes each
 * `control` and `defined` token as its text and every other token through the byte-level alphabet,
 * then decodes the bytes as UTF-8, replacing a malformed sequence. `span` is the longest of those
 * decodings in bytes, the most of a text one token stands for. `ends` holds `end`, the declared
 * `ends`, and each token `collectEndTokens` names. Thrown with the `FORMAT` code at construction as
 * `checkVocabulary` states. A vocabulary may lack the character of some byte values; `encode` then
 * throws with the `ARGUMENT` code, naming the byte, for text that holds one, and encodes every other
 * text.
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
	readonly #alphabet: readonly string[]
	readonly #values: ReadonlyMap<string, number>
	readonly #begin: number | undefined
	readonly #prepend: boolean
	readonly #end: number | undefined
	readonly #ends: readonly number[]
	readonly #template: string | undefined
	readonly #span: number

	/**
	 * Creates a tokenizer over a byte-level BPE vocabulary.
	 *
	 * @param tokens - The tokens, by id
	 * @param types - Each token's `TOKEN_TYPES` value, by id
	 * @param merges - The merges, each as `"a b"`, in rank order
	 * @param patterns - The global patterns that split text into pieces, in order
	 * @param begin - The beginning-of-sequence id, if any
	 * @param prepend - If `true`, every encoding opens with `begin`; if `false`, none does. Default:
	 * `false`
	 * @param end - The end-of-sequence id, if any
	 * @param ends - The end-of-turn and end-of-message ids, if any
	 * @param template - The chat template source, if any
	 */
	constructor(
		tokens: readonly string[],
		types: readonly number[],
		merges: readonly string[],
		patterns: readonly RegExp[],
		begin?: number,
		prepend = false,
		end?: number,
		ends: readonly number[] = [],
		template?: string,
	) {
		const declared = end === undefined ? ends : [end, ...ends]
		checkVocabulary(tokens, types, merges, begin, prepend, declared)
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
		this.#alphabet = buildByteTable()
		this.#values = new Map(this.#alphabet.map((character, byte) => [character, byte]))
		this.#begin = begin
		this.#prepend = prepend
		this.#end = end
		this.#ends = Object.freeze(collectEndTokens(tokens, declared))
		this.#template = template
		this.#span = tokens.reduce((longest, _, id) => Math.max(longest, this.bytes(id).length), 0)
	}

	/** Holds the most UTF-8 bytes of text one token stands for. */
	get span(): number {
		return this.#span
	}

	/** Holds the chat template source, or undefined when the vocabulary carries none. */
	get template(): string | undefined {
		return this.#template
	}

	/** Holds the beginning-of-sequence id, or undefined when the vocabulary names none. */
	get begin(): number | undefined {
		return this.#begin
	}

	/** Holds the end-of-sequence id, or undefined when the vocabulary names none. */
	get end(): number | undefined {
		return this.#end
	}

	/** Holds every token id that ends a generation, ascending. */
	get ends(): readonly number[] {
		return this.#ends
	}

	encode(text: string): readonly number[] {
		const parts = this.#split === undefined ? [text] : text.split(this.#split)
		const ids = parts.flatMap((part, index) =>
			index % 2 === 1 ? [this.#readId(part)] : this.#encodeText(part),
		)
		return this.#begin === undefined || !this.#prepend ? ids : [this.#begin, ...ids]
	}

	decode(tokens: readonly number[]): string {
		return new TextDecoder().decode(joinBytes(tokens.map((id) => this.bytes(id))))
	}

	bytes(token: number): Uint8Array<ArrayBuffer> {
		const text = Number.isInteger(token) ? this.#tokens[token] : undefined
		if (text === undefined) {
			throw new LearnError(
				`Token id ${String(token)} is outside the vocabulary of ${this.#tokens.length} tokens.`,
				{ code: 'ARGUMENT', context: { id: token, size: this.#tokens.length } },
			)
		}
		if (this.#specials.has(token)) return UTF8_ENCODER.encode(text)
		return joinBytes(
			Array.from(text, (character) => {
				const byte = this.#values.get(character)
				return byte === undefined ? UTF8_ENCODER.encode(character) : Uint8Array.of(byte)
			}),
		)
	}

	// Splits text by each pattern in turn, then encodes each piece.
	#encodeText(text: string): readonly number[] {
		const pieces = this.#patterns.reduce<readonly string[]>(
			(current, pattern) => current.flatMap((piece) => splitPieces(piece, pattern)),
			text.length === 0 ? [] : [text],
		)
		return pieces.flatMap((piece) =>
			new WordMerge(
				Array.from(UTF8_ENCODER.encode(piece), (byte) => this.#alphabet[byte] ?? ''),
				this.#ranks,
			)
				.execute()
				.map((symbol) => this.#readId(symbol)),
		)
	}

	// A merge only joins two tokens into a token, so a symbol without an id is one byte's character
	// that the vocabulary lacks.
	#readId(token: string): number {
		const id = this.#ids.get(token)
		if (id !== undefined) return id
		const byte = this.#values.get(token)
		const named =
			byte === undefined ? renderQuoted(token) : `0x${byte.toString(16).padStart(2, '0')}`
		throw new LearnError(
			`The text holds the byte ${named}, which the vocabulary has no token for; remove that byte from the text to encode it.`,
			{ code: 'ARGUMENT', context: { byte, token } },
		)
	}
}
