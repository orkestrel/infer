import type { OptionFieldsFor } from '@orkestrel/contract'
import type { MaskInterface, MaskState, ProseMaskOptions, TokenizerInterface } from '../types.js'
import {
	isArray,
	isNonNegativeInteger,
	isObject,
	isSafeInteger,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { InferError } from '../errors.js'
import { isMaskState } from '../validators.js'

/**
 * Refuses delimiter-led JSON/fence openings while prose is owed and blocks embedded JSON object
 * or fenced code-block starts after prose opens.
 *
 * @remarks
 * `state.key` transitions across `'owed'`, `'open'`, `'brace'`, `'tick1'`, and `'tick2'`. While
 * `'owed'`, the mask refuses every id in `refused` plus every token whose trimmed text starts with
 * `{`, `[`, or `` ` `` (or contains `{"` or ```` ``` ````). After prose opens, `'open'` refuses
 * tokens containing `{"` or ```` ``` ````, transitions to `'brace'` whenever the trimmed token ends
 * with `{` (also refusing `"`-initial tokens across whitespace), and tracks 1–2 trailing backticks
 * (`'tick1'` / `'tick2'`) so split consecutive backtick tokens cannot form ```` ``` ````. Per-tokenizer
 * vocabulary tables are cached through a `WeakMap`.
 *
 * @example
 * ```ts
 * const mask = new ProseMask({ tokenizer, refused: tokenizer.ends })
 * mask.advance(mask.clear(), tokenizer.encode('Yes')[0] ?? 0).key // 'open'
 * ```
 */
export class ProseMask implements MaskInterface {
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
	static readonly #decoder = new TextDecoder()
	static readonly #visiblePattern = /[^\s\p{Cc}\p{Default_Ignorable_Code_Point}]/u
	static readonly #vocabCache = new WeakMap<
		TokenizerInterface,
		{
			readonly length: number
			readonly flags: Uint16Array
			readonly owedIds: readonly number[]
			readonly openIds: readonly number[]
			readonly braceIds: readonly number[]
			readonly tick1Ids: readonly number[]
			readonly tick2Ids: readonly number[]
		}
	>()
	static readonly #tokenFlags = new WeakMap<TokenizerInterface, Map<number, number>>()
	static readonly #owed: MaskState = Object.freeze({ key: 'owed', accepted: false, free: false })
	static readonly #open: MaskState = Object.freeze({ key: 'open', accepted: true, free: false })
	static readonly #brace: MaskState = Object.freeze({ key: 'brace', accepted: true, free: false })
	static readonly #tick1: MaskState = Object.freeze({ key: 'tick1', accepted: true, free: false })
	static readonly #tick2: MaskState = Object.freeze({ key: 'tick2', accepted: true, free: false })
	readonly #tokenizer: TokenizerInterface
	readonly #refused: ReadonlySet<number>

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
	}

	/**
	 * Returns the initial `'owed'` state for a prose turn.
	 *
	 * @returns The initial immutable mask state
	 */
	clear(): MaskState {
		return ProseMask.#owed
	}

	/**
	 * Masks disallowed token logits in place for `'owed'`, `'open'`, `'brace'`, `'tick1'`, or `'tick2'`.
	 *
	 * @param state - The current mask state
	 * @param logits - Next-token logits modified in place
	 */
	mask(state: MaskState, logits: Float32Array): void {
		const key = this.#stateKey(state)
		const vocab = this.#vocab(logits.length)
		if (key === 'owed') {
			for (const id of this.#refused) {
				if (id < logits.length) logits[id] = Number.NEGATIVE_INFINITY
			}
			for (const id of vocab.owedIds) logits[id] = Number.NEGATIVE_INFINITY
			return
		}
		const refused =
			key === 'brace'
				? vocab.braceIds
				: key === 'tick2'
					? vocab.tick2Ids
					: key === 'tick1'
						? vocab.tick1Ids
						: vocab.openIds
		for (const id of refused) logits[id] = Number.NEGATIVE_INFINITY
	}

	/**
	 * Advances a state by one emitted token id.
	 *
	 * @param state - The current mask state
	 * @param token - The emitted token id
	 * @returns The next immutable mask state
	 */
	advance(state: MaskState, token: number): MaskState {
		const key = this.#stateKey(state)
		const flags = this.#flagsFor(token)
		if (key === 'owed') {
			if ((flags & ProseMask.#flagOpens) === 0) return ProseMask.#owed
			return ProseMask.#nextOpenState(flags)
		}
		if (key === 'brace' && (flags & ProseMask.#flagVisible) === 0) return ProseMask.#brace
		if (key === 'tick1' && (flags & ProseMask.#flagStartsTick) !== 0) {
			if (
				(flags & ProseMask.#flagEndsDoubleTick) !== 0 ||
				(flags & ProseMask.#flagEndsTick) !== 0
			) {
				return ProseMask.#tick2
			}
		}
		return ProseMask.#nextOpenState(flags)
	}

	/**
	 * Returns a fresh packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words for
	 * the current state.
	 *
	 * @param state - The current mask state
	 * @param vocabulary - The model's vocabulary size
	 * @returns A fresh allowed-token bitset
	 */
	bitset(state: MaskState, vocabulary: number): Uint32Array | undefined {
		if (!isNonNegativeInteger(vocabulary) || !isSafeInteger(vocabulary)) {
			throw new InferError(
				`A prose mask bitset requires a non-negative safe integer vocabulary size; it received ${String(vocabulary)}.`,
				{ code: 'ARGUMENT', context: { vocabulary } },
			)
		}
		const key = this.#stateKey(state)
		const words = new Uint32Array(Math.ceil(vocabulary / 32)).fill(0xffffffff)
		if (vocabulary % 32 !== 0) words[words.length - 1] = 2 ** (vocabulary % 32) - 1
		const vocab = this.#vocab(vocabulary)
		if (key === 'owed') {
			for (const id of this.#refused) {
				if (id >= vocabulary) continue
				words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
			}
			for (const id of vocab.owedIds) {
				words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
			}
			return words
		}
		const refused =
			key === 'brace'
				? vocab.braceIds
				: key === 'tick2'
					? vocab.tick2Ids
					: key === 'tick1'
						? vocab.tick1Ids
						: vocab.openIds
		for (const id of refused) {
			words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
		}
		return words
	}

	// Refuses a state this mask never builds, and returns its canonical key.
	#stateKey(state: MaskState): 'owed' | 'open' | 'brace' | 'tick1' | 'tick2' {
		if (
			!isMaskState(state) ||
			(state.key !== 'owed' &&
				state.key !== 'open' &&
				state.key !== 'brace' &&
				state.key !== 'tick1' &&
				state.key !== 'tick2')
		) {
			throw new InferError('A prose mask requires a state its clear or advance built.', {
				code: 'ARGUMENT',
			})
		}
		return state.key
	}

	// Returns cached bit flags for one token id, decoding it once per tokenizer.
	#flagsFor(token: number): number {
		const cached = ProseMask.#tokenFlags.get(this.#tokenizer)
		const table = cached ?? new Map<number, number>()
		if (cached === undefined) ProseMask.#tokenFlags.set(this.#tokenizer, table)
		const existing = table.get(token)
		if (existing !== undefined) return existing
		const text = ProseMask.#decoder.decode(this.#tokenizer.bytes(token))
		const flags = ProseMask.#classifyText(text)
		table.set(token, flags)
		return flags
	}

	// Returns cached vocabulary refusal lists for `(tokenizer, length)`.
	#vocab(length: number): {
		readonly length: number
		readonly flags: Uint16Array
		readonly owedIds: readonly number[]
		readonly openIds: readonly number[]
		readonly braceIds: readonly number[]
		readonly tick1Ids: readonly number[]
		readonly tick2Ids: readonly number[]
	} {
		const cached = ProseMask.#vocabCache.get(this.#tokenizer)
		if (cached !== undefined && cached.length === length) return cached
		const flags = new Uint16Array(length)
		const owedIds: number[] = []
		const openIds: number[] = []
		const braceIds: number[] = []
		const tick1Ids: number[] = []
		const tick2Ids: number[] = []
		for (let id = 0; id < length; id += 1) {
			const entry =
				cached !== undefined && id < cached.length ? (cached.flags[id] ?? 0) : this.#flagsFor(id)
			flags[id] = entry
			if ((entry & ProseMask.#flagRefuseOwed) !== 0) owedIds.push(id)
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
		}
		const built = {
			length,
			flags,
			owedIds: Object.freeze(owedIds),
			openIds: Object.freeze(openIds),
			braceIds: Object.freeze(braceIds),
			tick1Ids: Object.freeze(tick1Ids),
			tick2Ids: Object.freeze(tick2Ids),
		}
		ProseMask.#vocabCache.set(this.#tokenizer, built)
		return built
	}

	// Maps trailing delimiter flags to the next open-phase state.
	static #nextOpenState(flags: number): MaskState {
		if ((flags & ProseMask.#flagEndsBrace) !== 0) return ProseMask.#brace
		if ((flags & ProseMask.#flagEndsDoubleTick) !== 0) return ProseMask.#tick2
		if ((flags & ProseMask.#flagEndsTick) !== 0) return ProseMask.#tick1
		return ProseMask.#open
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
			(endsDoubleTick ? ProseMask.#flagEndsDoubleTick : 0)
		)
	}
}
