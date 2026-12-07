import type { OptionFieldsFor } from '@orkestrel/contract'
import type { TokenizerInterface, TokenizerOptions } from '../types.js'
import {
	defaultOption,
	isArray,
	isBoolean,
	isNumber,
	isString,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { TOKEN_TYPES, UTF8_ENCODER } from '../constants.js'
import { InferError } from '../errors.js'
import {
	buildByteTable,
	checkVocabulary,
	collectEndTokens,
	joinBytes,
	escapePattern,
	quoteFaultText,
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
	readonly #byteCache: Array<Uint8Array<ArrayBuffer> | undefined>
	readonly #span: number

	/**
	 * Creates a tokenizer over a byte-level BPE vocabulary.
	 *
	 * @param options - The vocabulary, the split patterns, and the ids and chat template the base file
	 * names
	 */
	constructor(options: TokenizerOptions) {
		const resolved = resolveOptions(
			options,
			{
				tokens: requiredOption((value): value is readonly string[] => isArray(value)),
				types: requiredOption((value): value is readonly number[] => isArray(value)),
				merges: requiredOption((value): value is readonly string[] => isArray(value)),
				patterns: requiredOption((value): value is readonly RegExp[] => isArray(value)),
				begin: optionalOption(isNumber),
				prepend: defaultOption(isBoolean, false),
				end: optionalOption(isNumber),
				ends: defaultOption((value): value is readonly number[] => isArray(value), []),
				template: optionalOption(isString),
			} satisfies OptionFieldsFor<TokenizerOptions>,
			{
				door: 'Tokenizer',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'Tokenizer')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					const declared =
						candidate.end === undefined ? candidate.ends : [candidate.end, ...candidate.ends]
					checkVocabulary(
						candidate.tokens,
						candidate.types,
						candidate.merges,
						candidate.begin,
						candidate.prepend,
						declared,
					)
				},
			},
		)
		const { tokens, types, merges, patterns, begin, prepend, end, ends, template } = resolved
		const declared = end === undefined ? ends : [end, ...ends]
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
		this.#byteCache = Array.from({ length: this.#tokens.length })
		this.#span = tokens.reduce((longest, _, id) => Math.max(longest, this.#readBytes(id).length), 0)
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
		return new TextDecoder().decode(joinBytes(tokens.map((id) => this.#readBytes(id))))
	}

	bytes(token: number): Uint8Array<ArrayBuffer> {
		return this.#readBytes(token).slice()
	}

	// Returns the cached byte slice for `token`, decoding and caching it on first access.
	#readBytes(token: number): Uint8Array<ArrayBuffer> {
		const text = Number.isInteger(token) ? this.#tokens[token] : undefined
		if (text === undefined) {
			throw new InferError(
				`Token id ${String(token)} is outside the vocabulary of ${this.#tokens.length} tokens.`,
				{ code: 'ARGUMENT', context: { id: token, size: this.#tokens.length } },
			)
		}
		const cached = this.#byteCache[token]
		if (cached !== undefined) return cached
		const resolved = this.#specials.has(token)
			? UTF8_ENCODER.encode(text)
			: joinBytes(
					Array.from(text, (character) => {
						const byte = this.#values.get(character)
						return byte === undefined ? UTF8_ENCODER.encode(character) : Uint8Array.of(byte)
					}),
				)
		this.#byteCache[token] = resolved
		return resolved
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
				{ ranks: this.#ranks },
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
			byte === undefined ? quoteFaultText(token) : `0x${byte.toString(16).padStart(2, '0')}`
		throw new InferError(
			`The text holds the byte ${named}, which the vocabulary has no token for; remove that byte from the text to encode it.`,
			{ code: 'ARGUMENT', context: { byte, token } },
		)
	}
}
