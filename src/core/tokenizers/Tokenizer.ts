import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	TextRange,
	TokenizerEncodeOptions,
	TokenizerInterface,
	TokenizerOptions,
} from '../types.js'
import {
	defaultOption,
	isArray,
	isBoolean,
	isNumber,
	isRegExp,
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
	matchesLiteralRange,
	quoteFaultText,
	splitPieces,
} from '../helpers.js'
import { isTextRange } from '../validators.js'
import { WordMerge } from './WordMerge.js'

/**
 * Encodes text into token ids and decodes token ids into text with a byte-level BPE vocabulary, as a
 * GGUF base file's `tokenizer.ggml.*` metadata defines it.
 *
 * @remarks
 * Encoding splits every `control` and `defined` token out of the text first, longest first at each
 * position, and emits its id unless `options.special` is `false` or the match overlaps a range in
 * `options.literal` (leaving non-special text contiguous across literal boundaries so BPE merges
 * stay intact, while splitting any synthetic BPE merge that equals a special id back to bytes). It
 * splits the rest by `patterns` in order, maps each piece's UTF-8 bytes
 * to GPT-2's byte-level alphabet, merges each piece by the merge ranks through a `WordMerge`, and
 * emits each symbol's id. Each tokenizer keeps the ids of up to 131,072 distinct pieces of at most
 * 32 UTF-16 code units and, when full, evicts the piece it stored first, however often that piece
 * was read; the cache never changes the ids it returns. It prepends `begin` when `prepend` is
 * `true`. Decoding writes each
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
	static readonly #decoder = new TextDecoder()
	static readonly #capacity = 2 ** 17
	static readonly #reach = 32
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
	readonly #pieces = new Map<string, readonly number[]>()
	// Walks the cache from its oldest piece. One held iterator stays past every evicted entry, where a
	// fresh one would scan the holes they leave on each eviction.
	readonly #oldest = this.#pieces.keys()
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
		// Each copy is this tokenizer's own, so a walk never moves a caller's pattern.
		this.#patterns = patterns.map((pattern) =>
			isRegExp(pattern) ? new RegExp(pattern.source, pattern.flags) : pattern,
		)
		this.#specials = new Set(specials)
		this.#split =
			texts.length === 0
				? undefined
				: new RegExp(texts.map((token) => escapePattern(token)).join('|'), 'gu')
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

	/** Holds every `control` and `defined` special token id in the vocabulary. */
	get specials(): ReadonlySet<number> {
		return new Set(this.#specials)
	}

	encode(text: string, options?: TokenizerEncodeOptions): readonly number[] {
		const resolved =
			options === undefined
				? { special: true, literal: undefined }
				: resolveOptions(
						options,
						{
							special: defaultOption(isBoolean, true),
							literal: optionalOption((value): value is readonly TextRange[] => isArray(value)),
						} satisfies OptionFieldsFor<TokenizerEncodeOptions>,
						{
							door: 'Tokenizer.encode',
							refuse: (fault) => {
								const cause = optionFaultToError(fault, 'Tokenizer.encode')
								return new InferError(cause.message, {
									code: 'ARGUMENT',
									...(fault.key === undefined ? {} : { context: { field: fault.key } }),
									cause,
								})
							},
							check: (candidate) => {
								if (candidate.literal === undefined) return
								for (let index = 0; index < candidate.literal.length; index += 1) {
									const range = candidate.literal[index]
									if (!isTextRange(range) || range.end > text.length) {
										throw new InferError(
											`The literal range at index ${index} is outside [0, ${text.length}] or not a valid TextRange.`,
											{ code: 'ARGUMENT', context: { field: 'literal', index } },
										)
									}
								}
							},
						},
					)
		const ids = this.#encodeWithRanges(text, resolved.special, resolved.literal)
		return this.#begin === undefined || !this.#prepend ? ids : [this.#begin, ...ids]
	}

	decode(tokens: readonly number[]): string {
		return Tokenizer.#decoder.decode(joinBytes(tokens.map((id) => this.#readBytes(id))))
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

	// Splits text on special tokens outside `literal` ranges while keeping adjacent plain text fused.
	#encodeWithRanges(
		text: string,
		special: boolean,
		literal: readonly TextRange[] | undefined,
	): readonly number[] {
		if (!special || this.#split === undefined) return this.#encodeText(text)
		const hasLiteral = literal !== undefined && literal.length > 0
		const matches = Array.from(text.matchAll(this.#split)).filter(
			(match) =>
				!hasLiteral || !matchesLiteralRange(match.index, match.index + match[0].length, literal),
		)
		if (matches.length === 0) return this.#encodeText(text)
		const ids: number[] = []
		let cursor = 0
		for (let index = 0; index < matches.length; index += 1) {
			const match = matches[index]
			if (match === undefined) continue
			if (match.index > cursor) {
				for (const id of this.#encodeText(text.slice(cursor, match.index))) ids.push(id)
			}
			ids.push(this.#readId(match[0]))
			cursor = match.index + match[0].length
		}
		if (cursor < text.length) {
			for (const id of this.#encodeText(text.slice(cursor))) ids.push(id)
		}
		return ids
	}

	// Splits text by each pattern in turn, then encodes each piece without emitting special ids.
	#encodeText(text: string): readonly number[] {
		const pieces = this.#patterns.reduce<readonly string[]>(
			(current, pattern) => current.flatMap((piece) => this.#splitPiece(piece, pattern)),
			text.length === 0 ? [] : [text],
		)
		const ids: number[] = []
		for (const piece of pieces) {
			for (const id of this.#readPiece(piece)) ids.push(id)
		}
		return ids
	}

	// Splits text into the pieces `splitPieces` gives, reading each match through `exec` on a pattern
	// copy this tokenizer owns: `matchAll` clones its pattern and allocates an iterator on every call.
	// A pattern without the `g` flag takes `splitPieces`, which refuses it.
	#splitPiece(text: string, pattern: RegExp): readonly string[] {
		if (!pattern.global) return splitPieces(text, pattern)
		// A walk that threw left its position behind.
		pattern.lastIndex = 0
		const pieces: string[] = []
		let cursor = 0
		for (let match = pattern.exec(text); match !== null; match = pattern.exec(text)) {
			const found = match[0]
			if (match.index > cursor) pieces.push(text.slice(cursor, match.index))
			if (found.length > 0) pieces.push(found)
			// An empty match leaves the position in place, so the walk steps over one character: a
			// whole surrogate pair under the `u` or `v` flag, one unit without either.
			else {
				const paired = pattern.unicode || pattern.unicodeSets
				pattern.lastIndex += paired && (text.codePointAt(pattern.lastIndex) ?? 0) > 0xffff ? 2 : 1
			}
			cursor = match.index + found.length
		}
		if (cursor < text.length) pieces.push(text.slice(cursor))
		return pieces
	}

	// Returns a piece's ids, merging it when the cache lacks it, and keeps a short piece's ids in place
	// of the oldest ones held. A piece's ids depend on the piece alone, never on `special` or `literal`.
	#readPiece(piece: string): readonly number[] {
		if (piece.length > Tokenizer.#reach) return this.#mergePiece(piece)
		const cached = this.#pieces.get(piece)
		if (cached !== undefined) return cached
		const ids = this.#mergePiece(piece)
		if (this.#pieces.size >= Tokenizer.#capacity) {
			const oldest = this.#oldest.next()
			if (oldest.done !== true) this.#pieces.delete(oldest.value)
		}
		// A slice keeps the whole text it was cut from reachable, so the cache holds a copy.
		this.#pieces.set(piece.split('').join(''), ids)
		return ids
	}

	// Merges one piece's bytes by rank, and returns a merge that equals a special token to bytes.
	#mergePiece(piece: string): readonly number[] {
		return new WordMerge(
			Array.from(UTF8_ENCODER.encode(piece), (byte) => this.#alphabet[byte] ?? ''),
			{ ranks: this.#ranks },
		)
			.execute()
			.flatMap((symbol) => {
				const id = this.#readId(symbol)
				if (!this.#specials.has(id) || symbol.length <= 1) return [id]
				return Array.from(symbol, (character) => this.#readId(character))
			})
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
