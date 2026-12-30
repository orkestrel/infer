import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	MaskInterface,
	ProseMaskState,
	ProseMaskOptions,
	TokenizerInterface,
} from '../types.js'
import {
	isArray,
	isNonNegativeInteger,
	isObject,
	isSafeInteger,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { PROSE_OWED_LIMIT, REPETITION_PERIOD_LIMIT } from '../constants.js'
import { InferError } from '../errors.js'
import { scanRepetition } from '../helpers.js'
import { isProseMaskState } from '../validators.js'

/**
 * Refuses delimiter-led JSON/fence openings with a bounded owed phase, blocks embedded JSON
 * objects, fenced code blocks, and JSON keys inside unclosed `{` braces, and absorbs into
 * `'spent'` on repeated alphanumeric runs or periodic cycles.
 *
 * @remarks
 * `state.phase` transitions across `'owed'`, `'owed1'`, `'owed2'`, `'open'`, `'brace'`, `'tick1'`,
 * `'tick2'`, and `'spent'`. After `PROSE_OWED_LIMIT` (`2`) non-opening tokens in `'owed'`,
 * `'owed2'` refuses every non-opening token. Once prose opens, `depth` tracks unclosed `{` braces
 * and `quoted` tracks whether the last visible character was `"`, blocking `keyEnd`/`keyBrace`
 * tokens whenever `depth > 0` and `colon`/`colonBrace` tokens whenever `depth > 0 && quoted`.
 * Any `scanRepetition` finding on the trailing window (`REPETITION_PERIOD_LIMIT * 3` code units)
 * transitions to absorbing `'spent'`, which admits only `tokenizer.ends`.
 *
 * @example
 * ```ts
 * const mask = new ProseMask({ tokenizer, refused: tokenizer.ends })
 * mask.advance(mask.clear(), tokenizer.encode('Yes')[0] ?? 0).phase // 'open'
 * ```
 */
export class ProseMask implements MaskInterface<ProseMaskState> {
	static readonly #flagRefuseOwed = 1
	static readonly #flagOpens = 2
	static readonly #flagJsonStart = 4
	static readonly #flagStartsQuote = 8
	static readonly #flagEndsBrace = 16
	static readonly #flagVisible = 32
	static readonly #flagStartsTick = 64
	static readonly #flagStartsDoubleTick = 128
	static readonly #flagEndsTick = 256
	static readonly #flagEndsDoubleTick = 512
	static readonly #flagKeyEnd = 1024
	static readonly #flagKeyBrace = 2048
	static readonly #flagColon = 4096
	static readonly #flagColonBrace = 8192
	static readonly #flagNestedKey = 16384
	static readonly #tailLimit = REPETITION_PERIOD_LIMIT * 3
	static readonly #decoder = new TextDecoder()
	static readonly #visiblePattern = /[^\s\p{Cc}\p{Default_Ignorable_Code_Point}]/u
	static readonly #ignorablePattern = /[\p{Cc}\p{Cf}\p{Default_Ignorable_Code_Point}]+/gu
	static readonly #keyPattern = /"[^\r\n}"]*"\s*:|"\s*:/u
	static readonly #vocabCache = new WeakMap<
		TokenizerInterface,
		{
			readonly length: number
			readonly flags: Uint16Array
			readonly owedIds: readonly number[]
			readonly owed2Ids: readonly number[]
			readonly openIds: readonly number[]
			readonly braceIds: readonly number[]
			readonly tick1Ids: readonly number[]
			readonly tick2Ids: readonly number[]
			readonly keyIds: readonly number[]
			readonly colonIds: readonly number[]
			readonly nestedIds: readonly number[]
		}
	>()
	static readonly #tokenInfo = new WeakMap<
		TokenizerInterface,
		Map<number, { readonly flags: number; readonly text: string }>
	>()
	static readonly #owed: ProseMaskState = Object.freeze({
		key: 'owed:0:0',
		accepted: false,
		free: false,
		phase: 'owed',
		depth: 0,
		quoted: false,
		tail: '',
	})
	static readonly #owed1: ProseMaskState = Object.freeze({
		key: 'owed1:0:0',
		accepted: false,
		free: false,
		phase: 'owed1',
		depth: 0,
		quoted: false,
		tail: '',
	})
	static readonly #owed2: ProseMaskState = Object.freeze({
		key: 'owed2:0:0',
		accepted: false,
		free: false,
		phase: 'owed2',
		depth: 0,
		quoted: false,
		tail: '',
	})
	static readonly #owedLadder: readonly ProseMaskState[] = Object.freeze([
		ProseMask.#owed,
		ProseMask.#owed1,
		ProseMask.#owed2,
	])
	static readonly #spent: ProseMaskState = Object.freeze({
		key: 'spent:0:0',
		accepted: true,
		free: false,
		phase: 'spent',
		depth: 0,
		quoted: false,
		tail: '',
	})
	readonly #tokenizer: TokenizerInterface
	readonly #refused: ReadonlySet<number>
	readonly #ends: ReadonlySet<number>

	/**
	 * Creates a prose mask over a tokenizer.
	 *
	 * @param options - The tokenizer and the token ids refused while prose is owed
	 */
	constructor(options: ProseMaskOptions) {
		const resolved = resolveOptions(
			options,
			{
				tokenizer: requiredOption(
					(value): value is TokenizerInterface => isObject(value) && 'bytes' in value,
				),
				refused: requiredOption((value): value is readonly number[] => isArray(value)),
			} satisfies OptionFieldsFor<ProseMaskOptions>,
			{
				door: 'ProseMask',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'ProseMask')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (!candidate.refused.every((id) => isNonNegativeInteger(id) && isSafeInteger(id))) {
						throw new InferError(
							'A prose mask requires refused token ids that are non-negative safe integers.',
							{ code: 'ARGUMENT', context: { refused: candidate.refused } },
						)
					}
				},
			},
		)
		this.#tokenizer = resolved.tokenizer
		this.#refused = new Set(resolved.refused)
		this.#ends = new Set(resolved.tokenizer.ends)
	}

	/**
	 * Returns the initial `'owed'` state for a prose turn (`key: 'owed:0:0'`).
	 *
	 * @returns The initial immutable prose mask state
	 */
	clear(): ProseMaskState {
		return ProseMask.#owed
	}

	/**
	 * Masks disallowed token logits in place for the current prose mask state.
	 *
	 * @param state - The current prose mask state
	 * @param logits - Next-token logits modified in place
	 */
	mask(state: ProseMaskState, logits: Float32Array): void {
		const validated = this.#readState(state)
		if (validated.phase === 'spent') {
			for (let id = 0; id < logits.length; id += 1) {
				if (!this.#ends.has(id)) logits[id] = Number.NEGATIVE_INFINITY
			}
			return
		}
		const vocab = this.#vocab(logits.length)
		if (validated.phase === 'owed' || validated.phase === 'owed1') {
			for (const id of this.#refused) {
				if (id < logits.length) logits[id] = Number.NEGATIVE_INFINITY
			}
			for (const id of vocab.owedIds) logits[id] = Number.NEGATIVE_INFINITY
			return
		}
		if (validated.phase === 'owed2') {
			for (const id of this.#refused) {
				if (id < logits.length) logits[id] = Number.NEGATIVE_INFINITY
			}
			for (const id of vocab.owed2Ids) logits[id] = Number.NEGATIVE_INFINITY
			return
		}
		const refused =
			validated.phase === 'brace'
				? vocab.braceIds
				: validated.phase === 'tick2'
					? vocab.tick2Ids
					: validated.phase === 'tick1'
						? vocab.tick1Ids
						: vocab.openIds
		for (const id of refused) logits[id] = Number.NEGATIVE_INFINITY
		for (const id of vocab.nestedIds) logits[id] = Number.NEGATIVE_INFINITY
		if (validated.depth > 0) {
			for (const id of vocab.keyIds) logits[id] = Number.NEGATIVE_INFINITY
			if (validated.quoted) {
				for (const id of vocab.colonIds) logits[id] = Number.NEGATIVE_INFINITY
			}
		}
	}

	/**
	 * Advances a prose mask state by one emitted token id.
	 *
	 * @param state - The current prose mask state
	 * @param token - The emitted token id
	 * @returns The next immutable prose mask state
	 */
	advance(state: ProseMaskState, token: number): ProseMaskState {
		const validated = this.#readState(state)
		if (validated.phase === 'spent') return ProseMask.#spent
		const info = this.#infoFor(token)
		if (validated.phase === 'owed' || validated.phase === 'owed1' || validated.phase === 'owed2') {
			if (this.#refused.has(token) || (info.flags & ProseMask.#flagOpens) === 0) {
				const step =
					validated.phase === 'owed' ? 0 : validated.phase === 'owed1' ? 1 : PROSE_OWED_LIMIT
				return ProseMask.#owedLadder[Math.min(step + 1, PROSE_OWED_LIMIT)] ?? ProseMask.#owed2
			}
			const rawBytes = this.#tokenizer.bytes(token)
			const decoded = ProseMask.#decodeWithCarry([], rawBytes)
			if (scanRepetition(decoded.text) !== undefined) return ProseMask.#spent
			const nextTail = decoded.text.slice(-ProseMask.#tailLimit)
			const stepped = ProseMask.#stepDepthQuoted(0, false, false, 0, '', decoded.text)
			const nextPhase = ProseMask.#nextOpenPhase(info.flags)
			return ProseMask.#makeState(
				nextPhase,
				stepped.depth,
				stepped.quoted,
				stepped.inString,
				stepped.held,
				decoded.carry,
				nextTail,
			)
		}
		const rawBytes = this.#tokenizer.bytes(token)
		const decoded = ProseMask.#decodeWithCarry(validated.carry ?? [], rawBytes)
		const combined = `${validated.tail}${decoded.text}`
		if (scanRepetition(combined) !== undefined) return ProseMask.#spent
		const nextTail = combined.slice(-ProseMask.#tailLimit)
		const stepped = ProseMask.#stepDepthQuoted(
			validated.depth,
			validated.quoted,
			validated.string === true,
			validated.held ?? 0,
			validated.tail,
			decoded.text,
		)
		if (validated.phase === 'brace' && (info.flags & ProseMask.#flagVisible) === 0) {
			return ProseMask.#makeState(
				'brace',
				stepped.depth,
				stepped.quoted,
				stepped.inString,
				stepped.held,
				decoded.carry,
				nextTail,
			)
		}
		if (validated.phase === 'tick1' && (info.flags & ProseMask.#flagStartsTick) !== 0) {
			if (
				(info.flags & ProseMask.#flagEndsDoubleTick) !== 0 ||
				(info.flags & ProseMask.#flagEndsTick) !== 0
			) {
				return ProseMask.#makeState(
					'tick2',
					stepped.depth,
					stepped.quoted,
					stepped.inString,
					stepped.held,
					decoded.carry,
					nextTail,
				)
			}
		}
		const nextPhase = ProseMask.#nextOpenPhase(info.flags)
		return ProseMask.#makeState(
			nextPhase,
			stepped.depth,
			stepped.quoted,
			stepped.inString,
			stepped.held,
			decoded.carry,
			nextTail,
		)
	}

	/**
	 * Returns a fresh packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words for
	 * the current state.
	 *
	 * @param state - The current prose mask state
	 * @param vocabulary - The model's vocabulary size
	 * @returns A fresh allowed-token bitset
	 */
	bitset(state: ProseMaskState, vocabulary: number): Uint32Array | undefined {
		if (!isNonNegativeInteger(vocabulary) || !isSafeInteger(vocabulary)) {
			throw new InferError(
				`A prose mask bitset requires a non-negative safe integer vocabulary size; it received ${String(vocabulary)}.`,
				{ code: 'ARGUMENT', context: { vocabulary } },
			)
		}
		const validated = this.#readState(state)
		const wordCount = Math.ceil(vocabulary / 32)
		if (validated.phase === 'spent') {
			const words = new Uint32Array(wordCount)
			for (const id of this.#ends) {
				if (id >= 0 && id < vocabulary) {
					words[id >>> 5] = (words[id >>> 5] ?? 0) | (1 << (id & 31))
				}
			}
			return words
		}
		const words = new Uint32Array(wordCount).fill(0xffffffff)
		if (vocabulary % 32 !== 0) words[words.length - 1] = 2 ** (vocabulary % 32) - 1
		const vocab = this.#vocab(vocabulary)
		if (validated.phase === 'owed' || validated.phase === 'owed1') {
			for (const id of this.#refused) {
				if (id >= vocabulary) continue
				words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
			}
			for (const id of vocab.owedIds) {
				words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
			}
			return words
		}
		if (validated.phase === 'owed2') {
			for (const id of this.#refused) {
				if (id >= vocabulary) continue
				words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
			}
			for (const id of vocab.owed2Ids) {
				words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
			}
			return words
		}
		const refused =
			validated.phase === 'brace'
				? vocab.braceIds
				: validated.phase === 'tick2'
					? vocab.tick2Ids
					: validated.phase === 'tick1'
						? vocab.tick1Ids
						: vocab.openIds
		for (const id of refused) {
			words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
		}
		for (const id of vocab.nestedIds) {
			words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
		}
		if (validated.depth > 0) {
			for (const id of vocab.keyIds) {
				words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
			}
			if (validated.quoted) {
				for (const id of vocab.colonIds) {
					words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
				}
			}
		}
		return words
	}

	// Refuses a state this mask never builds, and returns it validated.
	#readState(state: ProseMaskState): ProseMaskState {
		if (!isProseMaskState(state)) {
			throw new InferError('A prose mask requires a state its clear or advance built.', {
				code: 'ARGUMENT',
			})
		}
		return state
	}

	// Returns cached decoded text and bit flags for one token id per tokenizer.
	#infoFor(token: number): { readonly flags: number; readonly text: string } {
		const cached = ProseMask.#tokenInfo.get(this.#tokenizer)
		const table = cached ?? new Map<number, { readonly flags: number; readonly text: string }>()
		if (cached === undefined) ProseMask.#tokenInfo.set(this.#tokenizer, table)
		const existing = table.get(token)
		if (existing !== undefined) return existing
		const text = ProseMask.#decoder.decode(this.#tokenizer.bytes(token))
		const built = { flags: ProseMask.#classifyText(text), text }
		table.set(token, built)
		return built
	}

	// Returns cached vocabulary refusal lists for `(tokenizer, length)`.
	#vocab(length: number): {
		readonly length: number
		readonly flags: Uint16Array
		readonly owedIds: readonly number[]
		readonly owed2Ids: readonly number[]
		readonly openIds: readonly number[]
		readonly braceIds: readonly number[]
		readonly tick1Ids: readonly number[]
		readonly tick2Ids: readonly number[]
		readonly keyIds: readonly number[]
		readonly colonIds: readonly number[]
		readonly nestedIds: readonly number[]
	} {
		const cached = ProseMask.#vocabCache.get(this.#tokenizer)
		if (cached !== undefined && cached.length === length) return cached
		const flags = new Uint16Array(length)
		const owedIds: number[] = []
		const owed2Ids: number[] = []
		const openIds: number[] = []
		const braceIds: number[] = []
		const tick1Ids: number[] = []
		const tick2Ids: number[] = []
		const keyIds: number[] = []
		const colonIds: number[] = []
		const nestedIds: number[] = []
		for (let id = 0; id < length; id += 1) {
			const entry =
				cached !== undefined && id < cached.length
					? (cached.flags[id] ?? 0)
					: this.#infoFor(id).flags
			flags[id] = entry
			if ((entry & ProseMask.#flagRefuseOwed) !== 0) owedIds.push(id)
			if ((entry & ProseMask.#flagOpens) === 0) owed2Ids.push(id)
			if ((entry & ProseMask.#flagNestedKey) !== 0) nestedIds.push(id)
			if ((entry & ProseMask.#flagJsonStart) !== 0) {
				openIds.push(id)
				braceIds.push(id)
				tick1Ids.push(id)
				tick2Ids.push(id)
			} else {
				if ((entry & ProseMask.#flagStartsQuote) !== 0) braceIds.push(id)
				if ((entry & ProseMask.#flagStartsDoubleTick) !== 0) tick1Ids.push(id)
				if ((entry & ProseMask.#flagStartsTick) !== 0) tick2Ids.push(id)
			}
			if ((entry & (ProseMask.#flagKeyEnd | ProseMask.#flagKeyBrace)) !== 0) keyIds.push(id)
			if ((entry & (ProseMask.#flagColon | ProseMask.#flagColonBrace)) !== 0) colonIds.push(id)
		}
		const built = {
			length,
			flags,
			owedIds: Object.freeze(owedIds),
			owed2Ids: Object.freeze(owed2Ids),
			openIds: Object.freeze(openIds),
			braceIds: Object.freeze(braceIds),
			tick1Ids: Object.freeze(tick1Ids),
			tick2Ids: Object.freeze(tick2Ids),
			keyIds: Object.freeze(keyIds),
			colonIds: Object.freeze(colonIds),
			nestedIds: Object.freeze(nestedIds),
		}
		ProseMask.#vocabCache.set(this.#tokenizer, built)
		return built
	}

	// Builds an immutable open-family `ProseMaskState`.
	static #makeState(
		phase: 'open' | 'brace' | 'tick1' | 'tick2',
		depth: number,
		quoted: boolean,
		inString: boolean,
		held: number,
		carry: readonly number[],
		tail: string,
	): ProseMaskState {
		const baseKey = `${phase}:${depth}:${quoted ? '1' : '0'}`
		const hasExtra = inString || held > 0 || carry.length > 0
		return Object.freeze({
			key: hasExtra ? `${baseKey}:${inString ? '1' : '0'}:${held}:${carry.join(',')}` : baseKey,
			accepted: true,
			free: false,
			phase,
			depth,
			quoted,
			tail,
			...(inString ? { string: true } : {}),
			...(held > 0 ? { held } : {}),
			...(carry.length > 0 ? { carry: Object.freeze([...carry]) } : {}),
		})
	}

	// Decodes `carry + raw` without emitting U+FFFD for valid incomplete trailing UTF-8 sequences.
	static #decodeWithCarry(
		carry: readonly number[],
		raw: Uint8Array,
	): { readonly text: string; readonly carry: readonly number[] } {
		if (carry.length === 0 && raw.length === 0) return { text: '', carry: [] }
		const merged = new Uint8Array(carry.length + raw.length)
		for (let i = 0; i < carry.length; i += 1) merged[i] = carry[i] ?? 0
		merged.set(raw, carry.length)
		let split = merged.length
		for (let back = 1; back <= 3 && back <= merged.length; back += 1) {
			const pos = merged.length - back
			const lead = merged[pos] ?? 0
			if (lead >= 0x80 && lead <= 0xbf) continue
			const needed =
				lead >= 0xc2 && lead <= 0xdf
					? 2
					: lead >= 0xe0 && lead <= 0xef
						? 3
						: lead >= 0xf0 && lead <= 0xf4
							? 4
							: 0
			if (needed > back) split = pos
			break
		}
		const complete = merged.subarray(0, split)
		const tail = split < merged.length ? Array.from(merged.subarray(split)) : []
		return { text: ProseMask.#decoder.decode(complete), carry: tail }
	}

	// Tracks unclosed `{` depth, string/escape state inside `{`, held `}` closes, and trailing `"`.
	static #stepDepthQuoted(
		depth: number,
		quoted: boolean,
		inString: boolean,
		held: number,
		priorTail: string,
		text: string,
	): {
		readonly depth: number
		readonly quoted: boolean
		readonly inString: boolean
		readonly held: number
	} {
		let trailingSlashes = 0
		for (let i = priorTail.length - 1; i >= 0 && priorTail.charCodeAt(i) === 0x5c; i -= 1) {
			trailingSlashes += 1
		}
		const state = {
			depth,
			quoted,
			inString: depth > 0 && inString,
			held: depth > 0 && inString ? held : 0,
			escaped: trailingSlashes % 2 === 1,
		}
		for (const ch of text) {
			if (state.escaped) {
				state.escaped = false
				if (ProseMask.#visiblePattern.test(ch)) state.quoted = false
				continue
			}
			if (ch === '\\') {
				state.escaped = true
				if (ProseMask.#visiblePattern.test(ch)) state.quoted = false
				continue
			}
			if (ch === '\r' || ch === '\n') {
				if (state.inString) {
					state.depth = Math.max(0, state.depth - state.held)
					state.inString = false
					state.held = 0
				}
				continue
			}
			if (state.depth > 0 && ch === '"') {
				state.inString = !state.inString
				if (!state.inString) state.held = 0
				state.quoted = true
				continue
			}
			if (ch === '{') {
				if (!state.inString) state.depth += 1
				state.quoted = false
				continue
			}
			if (ch === '}') {
				if (state.inString) {
					state.held += 1
				} else if (state.depth > 0) {
					state.depth -= 1
				}
				state.quoted = false
				continue
			}
			if (ProseMask.#visiblePattern.test(ch)) {
				state.quoted = ch === '"'
			}
		}
		if (state.depth === 0) {
			state.inString = false
			state.held = 0
		}
		return {
			depth: state.depth,
			quoted: state.quoted,
			inString: state.inString,
			held: state.held,
		}
	}

	// Returns true when one token opens a `{` and completes a JSON key/colon pattern while inside `{`.
	static #hasNestedKeyPattern(cleaned: string): boolean {
		let depth = 0
		let escaped = false
		let segStart = -1
		for (let i = 0; i < cleaned.length; i += 1) {
			const ch = cleaned.charAt(i)
			if (escaped) {
				escaped = false
				continue
			}
			if (ch === '\\') {
				escaped = true
				continue
			}
			if (ch === '{') {
				depth += 1
				if (depth === 1) segStart = i + 1
				continue
			}
			if (ch === '}' && depth > 0) {
				if (segStart >= 0 && ProseMask.#keyPattern.test(cleaned.slice(segStart, i))) {
					return true
				}
				depth -= 1
				if (depth === 0) segStart = -1
			}
		}
		return depth > 0 && segStart >= 0 && ProseMask.#keyPattern.test(cleaned.slice(segStart))
	}

	// Maps trailing delimiter flags to the next open-phase name.
	static #nextOpenPhase(flags: number): 'open' | 'brace' | 'tick1' | 'tick2' {
		if ((flags & ProseMask.#flagEndsBrace) !== 0) return 'brace'
		if ((flags & ProseMask.#flagEndsDoubleTick) !== 0) return 'tick2'
		if ((flags & ProseMask.#flagEndsTick) !== 0) return 'tick1'
		return 'open'
	}

	// Classifies one decoded token piece into compact refusal and transition flags.
	static #classifyText(text: string): number {
		const cleaned = text.replace(ProseMask.#ignorablePattern, '')
		const visible = ProseMask.#visiblePattern.test(cleaned)
		const trimmedStart = cleaned.trimStart()
		const trimmedEnd = cleaned.trimEnd()
		const hasJsonStart = cleaned.includes('{"') || cleaned.includes('```')
		const hasNestedKey = ProseMask.#hasNestedKeyPattern(cleaned)
		const startsDelim =
			trimmedStart.startsWith('{') || trimmedStart.startsWith('[') || trimmedStart.startsWith('`')
		const refuseOwed = startsDelim || hasJsonStart || hasNestedKey
		const opens = visible && !refuseOwed
		const startsQuote = trimmedStart.startsWith('"')
		const endsBrace = trimmedEnd.endsWith('{')
		const startsDoubleTick = cleaned.startsWith('``')
		const startsTick = cleaned.startsWith('`')
		const endsDoubleTick = cleaned.endsWith('``')
		const endsTick = cleaned.endsWith('`') && !endsDoubleTick
		const hasKeyPattern = ProseMask.#keyPattern.test(cleaned)
		const keyEnd = hasKeyPattern && !endsBrace
		const keyBrace = hasKeyPattern && endsBrace
		const startsColon = !hasKeyPattern && trimmedStart.startsWith(':')
		const colon = startsColon && !endsBrace
		const colonBrace = startsColon && endsBrace
		return (
			(refuseOwed ? ProseMask.#flagRefuseOwed : 0) |
			(opens ? ProseMask.#flagOpens : 0) |
			(hasJsonStart ? ProseMask.#flagJsonStart : 0) |
			(startsQuote ? ProseMask.#flagStartsQuote : 0) |
			(endsBrace ? ProseMask.#flagEndsBrace : 0) |
			(visible ? ProseMask.#flagVisible : 0) |
			(startsTick ? ProseMask.#flagStartsTick : 0) |
			(startsDoubleTick ? ProseMask.#flagStartsDoubleTick : 0) |
			(endsTick ? ProseMask.#flagEndsTick : 0) |
			(endsDoubleTick ? ProseMask.#flagEndsDoubleTick : 0) |
			(keyEnd ? ProseMask.#flagKeyEnd : 0) |
			(keyBrace ? ProseMask.#flagKeyBrace : 0) |
			(colon ? ProseMask.#flagColon : 0) |
			(colonBrace ? ProseMask.#flagColonBrace : 0) |
			(hasNestedKey ? ProseMask.#flagNestedKey : 0)
		)
	}
}
