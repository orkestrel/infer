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
import { REPETITION_PERIOD_LIMIT } from '../constants.js'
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
	static readonly #tailLimit = REPETITION_PERIOD_LIMIT * 3
	static readonly #decoder = new TextDecoder()
	static readonly #visiblePattern = /[^\s\p{Cc}\p{Default_Ignorable_Code_Point}]/u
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
	 * Returns the initial `'owed'` state for a prose turn.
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
				return validated.phase === 'owed' ? ProseMask.#owed1 : ProseMask.#owed2
			}
			const nextTail = info.text.slice(-ProseMask.#tailLimit)
			if (scanRepetition(nextTail) !== undefined) return ProseMask.#spent
			const [depth, quoted] = ProseMask.#stepDepthQuoted(0, false, info.text)
			const nextPhase = ProseMask.#nextOpenPhase(info.flags)
			return ProseMask.#makeState(nextPhase, depth, quoted, nextTail)
		}
		const nextTail = `${validated.tail}${info.text}`.slice(-ProseMask.#tailLimit)
		if (scanRepetition(nextTail) !== undefined) return ProseMask.#spent
		const [depth, quoted] = ProseMask.#stepDepthQuoted(validated.depth, validated.quoted, info.text)
		if (validated.phase === 'brace' && (info.flags & ProseMask.#flagVisible) === 0) {
			return ProseMask.#makeState('brace', depth, quoted, nextTail)
		}
		if (validated.phase === 'tick1' && (info.flags & ProseMask.#flagStartsTick) !== 0) {
			if (
				(info.flags & ProseMask.#flagEndsDoubleTick) !== 0 ||
				(info.flags & ProseMask.#flagEndsTick) !== 0
			) {
				return ProseMask.#makeState('tick2', depth, quoted, nextTail)
			}
		}
		const nextPhase = ProseMask.#nextOpenPhase(info.flags)
		return ProseMask.#makeState(nextPhase, depth, quoted, nextTail)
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
		for (let id = 0; id < length; id += 1) {
			const entry =
				cached !== undefined && id < cached.length
					? (cached.flags[id] ?? 0)
					: this.#infoFor(id).flags
			flags[id] = entry
			if ((entry & ProseMask.#flagRefuseOwed) !== 0) owedIds.push(id)
			if ((entry & ProseMask.#flagOpens) === 0) owed2Ids.push(id)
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
		}
		ProseMask.#vocabCache.set(this.#tokenizer, built)
		return built
	}

	// Builds an immutable open-family `ProseMaskState`.
	static #makeState(
		phase: 'open' | 'brace' | 'tick1' | 'tick2',
		depth: number,
		quoted: boolean,
		tail: string,
	): ProseMaskState {
		return Object.freeze({
			key: `${phase}:${depth}:${quoted ? '1' : '0'}`,
			accepted: true,
			free: false,
			phase,
			depth,
			quoted,
			tail,
		})
	}

	// Tracks unclosed `{` depth and whether the last visible character is `"`.
	static #stepDepthQuoted(
		depth: number,
		quoted: boolean,
		text: string,
	): readonly [number, boolean] {
		const state = { depth, quoted }
		for (const ch of text) {
			if (ch === '{') state.depth += 1
			else if (ch === '}' && state.depth > 0) state.depth -= 1
			if (ProseMask.#visiblePattern.test(ch)) {
				state.quoted = ch === '"'
			}
		}
		return [state.depth, state.quoted]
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
		const visible = ProseMask.#visiblePattern.test(text)
		const trimmedStart = text.trimStart()
		const trimmedEnd = text.trimEnd()
		const hasJsonStart = text.includes('{"') || text.includes('```')
		const startsDelim =
			trimmedStart.startsWith('{') || trimmedStart.startsWith('[') || trimmedStart.startsWith('`')
		const refuseOwed = startsDelim || hasJsonStart
		const opens = visible && !refuseOwed
		const startsQuote = trimmedStart.startsWith('"')
		const endsBrace = trimmedEnd.endsWith('{')
		const startsDoubleTick = text.startsWith('``')
		const startsTick = text.startsWith('`')
		const endsDoubleTick = text.endsWith('``')
		const endsTick = text.endsWith('`') && !endsDoubleTick
		const hasKeyPattern = ProseMask.#keyPattern.test(text)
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
			(colonBrace ? ProseMask.#flagColonBrace : 0)
		)
	}
}
