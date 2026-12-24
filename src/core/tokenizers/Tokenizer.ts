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
 * to GPT-2's byte-level alphabet, merges each piece by the merge ranks, and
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
	static readonly #retain = 4096
	readonly #tokens: readonly string[]
	readonly #ids: ReadonlyMap<string, number>
	readonly #units: Int32Array
	readonly #flags: Uint8Array
	readonly #table: Int32Array
	readonly #mask: number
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
	#bytes = new Uint8Array(256)
	#symbols = new Int32Array(256)
	#after = new Int32Array(256)
	#before = new Int32Array(256)
	#pairs = new Int32Array(256)
	#order = new Int32Array(768)
	#starts = new Int32Array(768)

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
		this.#units = Int32Array.from(this.#alphabet, (character) => this.#ids.get(character) ?? -1)
		this.#flags = new Uint8Array(tokens.length)
		for (const id of specials) this.#flags[id] = 1
		const slotCount = 2 ** Math.ceil(Math.log2(Math.max(16, merges.length * 2)))
		this.#mask = slotCount - 1
		this.#table = new Int32Array(slotCount * 4).fill(-1)
		for (let rank = 0; rank < merges.length; rank += 1) {
			const merge = merges[rank]
			if (merge === undefined) continue
			const space = merge.indexOf(' ')
			if (space <= 0 || space >= merge.length - 1) continue
			const left = this.#ids.get(merge.slice(0, space))
			const right = this.#ids.get(merge.slice(space + 1))
			const merged = this.#ids.get(`${merge.slice(0, space)}${merge.slice(space + 1)}`)
			if (left !== undefined && right !== undefined && merged !== undefined) {
				this.#storePair(left, right, rank, merged)
			}
		}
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
		const ids: number[] = []
		if (this.#begin !== undefined && this.#prepend) ids.push(this.#begin)
		this.#encodeWithRanges(text, resolved.special, resolved.literal, ids)
		return ids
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
		ids: number[],
	): void {
		if (!special || this.#split === undefined) {
			this.#encodeText(text, ids)
			return
		}
		const hasLiteral = literal !== undefined && literal.length > 0
		this.#split.lastIndex = 0
		let cursor = 0
		for (let match = this.#split.exec(text); match !== null; match = this.#split.exec(text)) {
			const found = match[0]
			const start = match.index
			const end = start + found.length
			if (hasLiteral && matchesLiteralRange(start, end, literal)) continue
			if (start > cursor) this.#encodeText(text.slice(cursor, start), ids)
			ids.push(this.#readId(found))
			cursor = end
		}
		if (cursor === 0) {
			this.#encodeText(text, ids)
			return
		}
		if (cursor < text.length) this.#encodeText(text.slice(cursor), ids)
	}

	// Splits text by each pattern in turn, then encodes each piece without emitting special ids.
	#encodeText(text: string, ids: number[]): void {
		if (text.length === 0) return
		this.#walkPieces(text, 0, ids)
	}

	// Walks patterns recursively without allocating intermediate piece arrays; each level owns its
	// own RegExp copy, so resetting `lastIndex` on entry keeps re-entrant walks isolated.
	#walkPieces(text: string, level: number, ids: number[]): void {
		const pattern = this.#patterns[level]
		if (pattern === undefined) {
			this.#readPiece(text, ids)
			return
		}
		if (!pattern.global) {
			for (const piece of splitPieces(text, pattern)) this.#walkPieces(piece, level + 1, ids)
			return
		}
		// A walk that threw left its position behind.
		pattern.lastIndex = 0
		let cursor = 0
		for (let match = pattern.exec(text); match !== null; match = pattern.exec(text)) {
			const found = match[0]
			if (match.index > cursor) this.#walkPieces(text.slice(cursor, match.index), level + 1, ids)
			if (found.length > 0) this.#walkPieces(found, level + 1, ids)
			// An empty match leaves the position in place, so the walk steps over one character: a
			// whole surrogate pair under the `u` or `v` flag, one unit without either.
			else {
				const paired = pattern.unicode || pattern.unicodeSets
				pattern.lastIndex += paired && (text.codePointAt(pattern.lastIndex) ?? 0) > 0xffff ? 2 : 1
			}
			cursor = match.index + found.length
		}
		if (cursor < text.length) this.#walkPieces(text.slice(cursor), level + 1, ids)
	}

	// Appends a piece's ids, merging it when the cache lacks it, and keeps a short piece's ids in
	// place of the oldest ones held. A piece's ids depend on the piece alone, never on `special` or
	// `literal`.
	#readPiece(piece: string, ids: number[]): void {
		if (piece.length === 1) {
			const code = piece.charCodeAt(0)
			if (code < 0x80) {
				const unit = this.#units[code] ?? -1
				if (unit === -1) throw this.#missingByte(code)
				ids.push(unit)
				return
			}
		}
		if (piece.length > Tokenizer.#reach) {
			this.#mergePiece(piece, ids)
			return
		}
		const cached = this.#pieces.get(piece)
		if (cached !== undefined) {
			for (let index = 0; index < cached.length; index += 1) {
				const id = cached[index]
				if (id !== undefined) ids.push(id)
			}
			return
		}
		const from = ids.length
		this.#mergePiece(piece, ids)
		if (this.#pieces.size >= Tokenizer.#capacity) {
			const oldest = this.#oldest.next()
			if (oldest.done !== true) this.#pieces.delete(oldest.value)
		}
		// A slice keeps the whole text it was cut from reachable, so the cache holds a copy.
		this.#pieces.set(piece.split('').join(''), ids.slice(from))
	}

	// Encodes one piece's UTF-8 bytes to vocabulary ids, merges them by rank through the integer
	// pair table, and expands any synthetic merge matching a special id back to raw bytes.
	#mergePiece(piece: string, ids: number[]): void {
		const length = piece.length
		if (length === 0) return
		const neededBytes = length * 3
		const retain = length <= Tokenizer.#retain
		const bytes = this.#takeBytes(neededBytes, retain)
		const count = this.#fillBytes(piece, bytes)
		if (count === 0) return
		const symbols = retain ? this.#growSymbols(count) : new Int32Array(count)
		for (let index = 0; index < count; index += 1) {
			const byte = bytes[index] ?? 0
			const unit = this.#units[byte] ?? -1
			if (unit === -1) throw this.#missingByte(byte)
			symbols[index] = unit
		}
		if (count === 1) {
			ids.push(symbols[0] ?? 0)
			return
		}
		const after = retain ? this.#growAfter(count) : new Int32Array(count)
		const before = retain ? this.#growBefore(count) : new Int32Array(count)
		const pairs = retain ? this.#growPairs(count) : new Int32Array(count)
		const heapCap = count * 3
		const order = retain ? this.#growOrder(heapCap) : new Int32Array(heapCap)
		const starts = retain ? this.#growStarts(heapCap) : new Int32Array(heapCap)
		const initialSize = this.#seedPairs(count, symbols, after, before, pairs, order, starts)
		this.#reducePairs(count, initialSize, symbols, after, before, pairs, order, starts)
		for (let pos = 0; pos < count; pos = after[pos] ?? count) {
			const end = after[pos] ?? count
			const id = symbols[pos] ?? 0
			if ((this.#flags[id] ?? 0) === 1 && end - pos > 1) {
				for (let byteIndex = pos; byteIndex < end; byteIndex += 1) {
					ids.push(this.#units[bytes[byteIndex] ?? 0] ?? 0)
				}
			} else {
				ids.push(id)
			}
		}
	}

	// Encodes ASCII pieces directly by charCodeAt, falling back to `encodeInto` on any non-ASCII unit.
	#fillBytes(piece: string, bytes: Uint8Array): number {
		const length = piece.length
		for (let index = 0; index < length; index += 1) {
			const code = piece.charCodeAt(index)
			if (code >= 0x80) return UTF8_ENCODER.encodeInto(piece, bytes).written ?? 0
			bytes[index] = code
		}
		return length
	}

	// Seeds the doubly-linked symbol spans and min-heap with every initially ranked adjacent pair.
	#seedPairs(
		count: number,
		symbols: Int32Array,
		after: Int32Array,
		before: Int32Array,
		pairs: Int32Array,
		order: Int32Array,
		starts: Int32Array,
	): number {
		for (let index = 0; index < count; index += 1) {
			after[index] = index + 1
			before[index] = index - 1
			pairs[index] = -1
		}
		let size = 0
		for (let index = 0; index < count - 1; index += 1) {
			const slot = this.#findPair(symbols[index] ?? 0, symbols[index + 1] ?? 0)
			pairs[index] = slot
			if (slot >= 0) {
				size = this.#pushHeap(order, starts, size, this.#table[slot + 2] ?? 0, index)
			}
		}
		return size
	}

	// Repeatedly merges the lowest-ranked (leftmost on ties) live adjacent pair until exhausted.
	#reducePairs(
		count: number,
		initialSize: number,
		symbols: Int32Array,
		after: Int32Array,
		before: Int32Array,
		pairs: Int32Array,
		order: Int32Array,
		starts: Int32Array,
	): void {
		const maxSteps = count * 3
		let size = initialSize
		for (let step = 0; step < maxSteps && size > 0; step += 1) {
			const rank = order[0] ?? 0
			const start = starts[0] ?? 0
			size -= 1
			if (size > 0) {
				order[0] = order[size] ?? 0
				starts[0] = starts[size] ?? 0
				this.#siftDown(order, starts, size)
			}
			const slot = pairs[start] ?? -1
			if (slot < 0 || (this.#table[slot + 2] ?? -1) !== rank) continue
			const middle = after[start] ?? count
			if (middle >= count) continue
			const end = after[middle] ?? count
			symbols[start] = this.#table[slot + 3] ?? 0
			after[start] = end
			if (end < count) before[end] = start
			pairs[middle] = -1
			const prior = before[start] ?? -1
			if (prior >= 0) {
				const priorSlot = this.#findPair(symbols[prior] ?? 0, symbols[start] ?? 0)
				pairs[prior] = priorSlot
				if (priorSlot >= 0) {
					size = this.#pushHeap(order, starts, size, this.#table[priorSlot + 2] ?? 0, prior)
				}
			}
			const nextSlot = end < count ? this.#findPair(symbols[start] ?? 0, symbols[end] ?? 0) : -1
			pairs[start] = nextSlot
			if (nextSlot >= 0) {
				size = this.#pushHeap(order, starts, size, this.#table[nextSlot + 2] ?? 0, start)
			}
		}
	}

	// Inserts one `(rank, start)` pair into the binary min-heap and returns the updated size.
	#pushHeap(
		order: Int32Array,
		starts: Int32Array,
		size: number,
		rank: number,
		start: number,
	): number {
		order[size] = rank
		starts[size] = start
		let current = size
		for (let step = 0; step <= size && current > 0; step += 1) {
			const parent = (current - 1) >> 1
			const parentRank = order[parent] ?? 0
			const parentStart = starts[parent] ?? 0
			if (parentRank < rank || (parentRank === rank && parentStart <= start)) break
			order[current] = parentRank
			starts[current] = parentStart
			order[parent] = rank
			starts[parent] = start
			current = parent
		}
		return size + 1
	}

	// Restores the binary min-heap order from index 0 after replacing the root.
	#siftDown(order: Int32Array, starts: Int32Array, size: number): void {
		const rank = order[0] ?? 0
		const start = starts[0] ?? 0
		let current = 0
		for (let step = 0; step < size; step += 1) {
			const left = (current << 1) + 1
			if (left >= size) break
			const right = left + 1
			const pickRight =
				right < size &&
				((order[right] ?? 0) < (order[left] ?? 0) ||
					((order[right] ?? 0) === (order[left] ?? 0) &&
						(starts[right] ?? 0) < (starts[left] ?? 0)))
			const child = pickRight ? right : left
			const childRank = order[child] ?? 0
			const childStart = starts[child] ?? 0
			if (rank < childRank || (rank === childRank && start <= childStart)) break
			order[current] = childRank
			starts[current] = childStart
			order[child] = rank
			starts[child] = start
			current = child
		}
	}

	// Stores `(left, right) -> (rank, merged)` in the open-addressed pair table; last rank wins.
	#storePair(left: number, right: number, rank: number, merged: number): void {
		const mixed = (Math.imul(left, 0x9e3779b1) ^ Math.imul(right, 0x85ebca6b)) >>> 0
		const base = (mixed ^ (mixed >>> 15)) & this.#mask
		for (let step = 0; step <= this.#mask; step += 1) {
			const slot = ((base + step) & this.#mask) * 4
			const existing = this.#table[slot] ?? -1
			if (existing === -1 || (existing === left && this.#table[slot + 1] === right)) {
				this.#table[slot] = left
				this.#table[slot + 1] = right
				this.#table[slot + 2] = rank
				this.#table[slot + 3] = merged
				return
			}
		}
	}

	// Returns the pair table offset for `(left, right)`, or `-1` when no merge ranks the pair.
	#findPair(left: number, right: number): number {
		const mixed = (Math.imul(left, 0x9e3779b1) ^ Math.imul(right, 0x85ebca6b)) >>> 0
		const base = (mixed ^ (mixed >>> 15)) & this.#mask
		for (let step = 0; step <= this.#mask; step += 1) {
			const slot = ((base + step) & this.#mask) * 4
			const existing = this.#table[slot] ?? -1
			if (existing === -1) return -1
			if (existing === left && this.#table[slot + 1] === right) return slot
		}
		return -1
	}

	// Builds the vocabulary error for a byte missing from `#units`, delegating formatting to `#readId`.
	#missingByte(byte: number): InferError {
		try {
			this.#readId(this.#alphabet[byte] ?? '')
		} catch (error) {
			if (error instanceof InferError) return error
			throw error
		}
		return new InferError(
			`The text holds the byte 0x${byte.toString(16).padStart(2, '0')}, which the vocabulary has no token for; remove that byte from the text to encode it.`,
			{ code: 'ARGUMENT', context: { byte, token: this.#alphabet[byte] ?? '' } },
		)
	}

	#takeBytes(needed: number, retain: boolean): Uint8Array {
		if (!retain) return new Uint8Array(needed)
		if (this.#bytes.length < needed) {
			const next = Math.min(Tokenizer.#retain * 3, Math.max(needed, this.#bytes.length * 2))
			this.#bytes = new Uint8Array(next)
		}
		return this.#bytes
	}

	#growSymbols(needed: number): Int32Array {
		if (this.#symbols.length < needed) {
			this.#symbols = new Int32Array(
				Math.min(Tokenizer.#retain, Math.max(needed, this.#symbols.length * 2)),
			)
		}
		return this.#symbols
	}

	#growAfter(needed: number): Int32Array {
		if (this.#after.length < needed) {
			this.#after = new Int32Array(
				Math.min(Tokenizer.#retain, Math.max(needed, this.#after.length * 2)),
			)
		}
		return this.#after
	}

	#growBefore(needed: number): Int32Array {
		if (this.#before.length < needed) {
			this.#before = new Int32Array(
				Math.min(Tokenizer.#retain, Math.max(needed, this.#before.length * 2)),
			)
		}
		return this.#before
	}

	#growPairs(needed: number): Int32Array {
		if (this.#pairs.length < needed) {
			this.#pairs = new Int32Array(
				Math.min(Tokenizer.#retain, Math.max(needed, this.#pairs.length * 2)),
			)
		}
		return this.#pairs
	}

	#growOrder(needed: number): Int32Array {
		if (this.#order.length < needed) {
			this.#order = new Int32Array(
				Math.min(Tokenizer.#retain * 3, Math.max(needed, this.#order.length * 2)),
			)
		}
		return this.#order
	}

	#growStarts(needed: number): Int32Array {
		if (this.#starts.length < needed) {
			this.#starts = new Int32Array(
				Math.min(Tokenizer.#retain * 3, Math.max(needed, this.#starts.length * 2)),
			)
		}
		return this.#starts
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
