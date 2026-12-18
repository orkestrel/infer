import type { OptionFieldsFor } from '@orkestrel/contract'
import type { CLIPTokenizerInterface, CLIPTokenizerOptions } from '../types.js'
import {
	arrayOf,
	defaultOption,
	isInteger,
	isString,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { CLIP_CONTEXT_LENGTH, CLIP_PATTERN, UTF8_ENCODER } from '../constants.js'
import { InferError } from '../errors.js'
import { buildByteTable, checkFaults, joinBytes, quoteFaultText } from '../helpers.js'
import { WordMerge } from './WordMerge.js'

/**
 * Tokenizes prompts into fixed-length CLIP token sequences and decodes token sequences back into
 * UTF-8 text using word-boundary byte-level BPE.
 *
 * @remarks
 * Encoding applies Unicode NFC normalization, collapses whitespace runs to one ASCII space, trims
 * leading and trailing whitespace, and lowercases the text before splitting with the CLIP pattern.
 * Each non-special piece is encoded to UTF-8 bytes, mapped through GPT-2's 256-byte alphabet with
 * `</w>` appended to the final symbol, merged by rank through `WordMerge`, and framed to `length`
 * tokens as `[begin, ...inner.slice(0, length - 2), end, ...pad]`. Decoding validates every token
 * id, skips `begin`, stops at the first `end`, maps byte-level characters back to bytes with byte
 * `0x20` for each `</w>`, concatenates all bytes before UTF-8 decoding so split multi-byte
 * characters reassemble, and trims the result. Invalid options, out-of-range token ids, and
 * unmapped symbols throw `InferError` with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * const tokenizer = new CLIPTokenizer({
 * 	tokens: ['<|startoftext|>', '<|endoftext|>', 'a</w>'],
 * 	merges: [],
 * 	begin: 0,
 * 	end: 1,
 * 	pad: 1,
 * 	length: 4,
 * })
 * tokenizer.encode('A') // [0, 2, 1, 1]
 * ```
 */
export class CLIPTokenizer implements CLIPTokenizerInterface {
	static readonly #decoder = new TextDecoder()
	readonly #tokens: readonly string[]
	readonly #ids: ReadonlyMap<string, number>
	readonly #ranks: ReadonlyMap<string, number>
	readonly #alphabet: readonly string[]
	readonly #values: ReadonlyMap<string, number>
	readonly #begin: number
	readonly #end: number
	readonly #pad: number
	readonly #length: number

	/**
	 * Creates a word-boundary BPE tokenizer over a CLIP vocabulary and merge list.
	 *
	 * @param options - The vocabulary tokens, ranked merge pairs, boundary ids, and fixed output
	 * length
	 */
	constructor(options: CLIPTokenizerOptions) {
		const resolved = resolveOptions(
			options,
			{
				tokens: requiredOption(arrayOf(isString)),
				merges: requiredOption(arrayOf(isString)),
				begin: requiredOption(isInteger),
				end: requiredOption(isInteger),
				pad: requiredOption(isInteger),
				length: defaultOption(isInteger, CLIP_CONTEXT_LENGTH),
			} satisfies OptionFieldsFor<CLIPTokenizerOptions>,
			{
				door: 'CLIPTokenizer',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'CLIPTokenizer')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					const size = candidate.tokens.length
					const unique = new Set(candidate.tokens)
					const malformed = candidate.merges.find((merge) => {
						const parts = merge.split(' ')
						return parts.length !== 2 || parts[0] === '' || parts[1] === ''
					})
					checkFaults(
						[
							[{ size }, size > 0, 'its vocabulary holds no tokens'],
							[{ size }, unique.size === size, 'its vocabulary holds duplicate tokens'],
							[
								{ merge: malformed },
								malformed === undefined,
								`its merge ${quoteFaultText(malformed ?? '')} is not two space-separated symbols`,
							],
							[
								{ begin: candidate.begin, size },
								candidate.begin >= 0 && candidate.begin < size,
								`its begin id ${String(candidate.begin)} is outside the vocabulary of ${size} tokens`,
							],
							[
								{ end: candidate.end, size },
								candidate.end >= 0 && candidate.end < size,
								`its end id ${String(candidate.end)} is outside the vocabulary of ${size} tokens`,
							],
							[
								{ begin: candidate.begin, end: candidate.end },
								candidate.begin !== candidate.end,
								`its begin id ${String(candidate.begin)} matches its end id ${String(candidate.end)}`,
							],
							[
								{ pad: candidate.pad, size },
								candidate.pad >= 0 && candidate.pad < size,
								`its pad id ${String(candidate.pad)} is outside the vocabulary of ${size} tokens`,
							],
							[
								{ length: candidate.length },
								candidate.length >= 2,
								`its length ${String(candidate.length)} is smaller than 2`,
							],
						],
						(named) => `A CLIP tokenizer refuses these options: ${named}.`,
					)
				},
			},
		)
		this.#tokens = [...resolved.tokens]
		this.#ids = new Map(this.#tokens.map((token, id) => [token, id]))
		this.#ranks = new Map(resolved.merges.map((merge, rank) => [merge, rank]))
		this.#alphabet = buildByteTable()
		this.#values = new Map(this.#alphabet.map((character, byte) => [character, byte]))
		this.#begin = resolved.begin
		this.#end = resolved.end
		this.#pad = resolved.pad
		this.#length = resolved.length
	}

	/** Holds the vocabulary token count. */
	get vocabulary(): number {
		return this.#tokens.length
	}

	/** Holds the fixed sequence length emitted by `encode`. */
	get length(): number {
		return this.#length
	}

	/** Holds the beginning-of-text token id. */
	get begin(): number {
		return this.#begin
	}

	/** Holds the end-of-text token id. */
	get end(): number {
		return this.#end
	}

	/** Holds the padding token id. */
	get pad(): number {
		return this.#pad
	}

	encode(text: string): readonly number[] {
		const cleaned = text.normalize('NFC').replace(/\s+/gu, ' ').trim().toLowerCase()
		const inner = Array.from(cleaned.matchAll(CLIP_PATTERN), ([piece]) => piece).flatMap((piece) =>
			this.#encodePiece(piece),
		)
		const content = [this.#begin, ...inner.slice(0, this.#length - 2), this.#end]
		return [...content, ...Array.from({ length: this.#length - content.length }, () => this.#pad)]
	}

	decode(tokens: readonly number[]): string {
		for (const id of tokens) {
			if (!Number.isInteger(id) || id < 0 || id >= this.#tokens.length) {
				throw new InferError(
					`Token id ${String(id)} is outside the vocabulary of ${this.#tokens.length} tokens.`,
					{ code: 'ARGUMENT', context: { id, size: this.#tokens.length } },
				)
			}
		}
		const stop = tokens.indexOf(this.#end)
		const active = (stop === -1 ? tokens : tokens.slice(0, stop)).filter((id) => id !== this.#begin)
		const joined = active.map((id) => this.#tokens[id] ?? '').join('')
		const bytes = joinBytes(
			joined
				.split('</w>')
				.flatMap((segment, index) =>
					index === 0
						? [this.#decodeSegment(segment)]
						: [Uint8Array.of(0x20), this.#decodeSegment(segment)],
				),
		)
		return CLIPTokenizer.#decoder.decode(bytes).trim()
	}

	// Encodes one pre-tokenized piece into vocabulary token ids.
	#encodePiece(piece: string): readonly number[] {
		if (piece === '<|startoftext|>' || piece === '<|endoftext|>') {
			const special = this.#ids.get(piece)
			if (special !== undefined) return [special]
		}
		const chars = Array.from(UTF8_ENCODER.encode(piece), (byte) => this.#alphabet[byte] ?? '')
		if (chars.length === 0) return []
		const symbols = [...chars.slice(0, -1), `${chars.at(-1) ?? ''}</w>`]
		return new WordMerge(symbols, { ranks: this.#ranks })
			.execute()
			.map((symbol) => this.#readId(symbol))
	}

	// Maps one byte-level alphabet segment back to raw bytes.
	#decodeSegment(segment: string): Uint8Array<ArrayBuffer> {
		return joinBytes(
			Array.from(segment, (character) => {
				const byte = this.#values.get(character)
				return byte === undefined ? UTF8_ENCODER.encode(character) : Uint8Array.of(byte)
			}),
		)
	}

	// Resolves one merged symbol to its vocabulary token id.
	#readId(token: string): number {
		const id = this.#ids.get(token)
		if (id !== undefined) return id
		throw new InferError(
			`The vocabulary has no token for ${quoteFaultText(token)}; supply a complete byte-level vocabulary to encode this text.`,
			{ code: 'ARGUMENT', context: { token } },
		)
	}
}
