import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	MaskInterface,
	MaskState,
	SpanMaskInterface,
	SpanMaskOptions,
	SpanMaskState,
} from '../types.js'
import {
	attempt,
	defaultOption,
	isArray,
	isBoolean,
	isNonNegativeInteger,
	isNumber,
	isSafeInteger,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { InferError } from '../errors.js'
import { buildTokenPrefixTable } from '../helpers.js'
import { isMaskInterface, isSpanMaskState } from '../validators.js'

/**
 * Gates an inner `MaskInterface` behind a multi-token opening delimiter sequence, remaining
 * unconstrained while matching the delimiter and optionally forcing the delimiter once a free-phase
 * token limit is reached or resetting after each accepted inner span.
 *
 * @remarks
 * Operates as a two-phase state machine (`free` and `inner`) over KMP prefix transitions on
 * `open`. While in `free` below `limit`, `state.free` stays `true` so fast unmasked selection
 * remains active; once `count` reaches `limit`, `mask` admits only the next token of `open` and
 * `force` emits the remaining delimiter tokens. When `repeat` is `true`, reaching an accepted
 * inner state transitions back to `free` instead of accepting end-of-generation. Construction
 * refuses an invalid inner mask, an empty or non-integer `open` sequence, or a negative or
 * non-integer `limit` with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * const mask = new SpanMask({ inner, open: [10], limit: 32 })
 * const state = mask.clear()
 * state.phase // 'free'
 * ```
 */
export class SpanMask<TInner extends MaskState = MaskState> implements SpanMaskInterface<TInner> {
	readonly #inner: MaskInterface<TInner>
	readonly #open: readonly number[]
	readonly #table: Int32Array
	readonly #limit: number | undefined
	readonly #repeat: boolean
	readonly #initial: SpanMaskState<TInner>

	/**
	 * Creates a span mask gating an inner constraint mask behind a delimiter sequence.
	 *
	 * @param options - The inner mask, opening delimiter token ids, optional free-phase limit, and
	 * repeat switch
	 */
	constructor(options: SpanMaskOptions<TInner>) {
		const resolved = resolveOptions(
			options,
			{
				inner: requiredOption((value): value is MaskInterface<TInner> => isMaskInterface(value)),
				open: requiredOption((value): value is readonly number[] => isArray(value)),
				limit: optionalOption(isNumber),
				repeat: defaultOption(isBoolean, false),
			} satisfies OptionFieldsFor<SpanMaskOptions<TInner>>,
			{
				door: 'SpanMask',
				refuse: (fault) => {
					if (fault.key === 'inner') {
						return new InferError('A span mask requires an inner MaskInterface.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.key === 'limit') {
						return new InferError(
							`A span mask requires a non-negative safe integer limit; it received ${String(fault.received)}.`,
							{ code: 'ARGUMENT', context: { limit: fault.received } },
						)
					}
					const cause = optionFaultToError(fault, 'SpanMask')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (
						candidate.open.length === 0 ||
						!candidate.open.every((token) => isNonNegativeInteger(token) && isSafeInteger(token))
					) {
						throw new InferError(
							'A span mask requires a non-empty open sequence of non-negative safe integer token ids.',
							{ code: 'ARGUMENT', context: { open: candidate.open } },
						)
					}
					if (
						candidate.limit !== undefined &&
						(!isNonNegativeInteger(candidate.limit) || !isSafeInteger(candidate.limit))
					) {
						throw new InferError(
							`A span mask requires a non-negative safe integer limit; it received ${String(candidate.limit)}.`,
							{ code: 'ARGUMENT', context: { limit: candidate.limit } },
						)
					}
				},
			},
		)
		this.#inner = resolved.inner
		this.#open = Object.freeze([...resolved.open])
		this.#table = buildTokenPrefixTable(this.#open)
		this.#limit = resolved.limit
		this.#repeat = resolved.repeat
		this.#initial = this.#buildFreeState(0, 0, this.#limit !== 0)
	}

	get inner(): MaskInterface<TInner> {
		return this.#inner
	}

	get open(): readonly number[] {
		return this.#open
	}

	get limit(): number | undefined {
		return this.#limit
	}

	get repeat(): boolean {
		return this.#repeat
	}

	/**
	 * Returns a fresh initial span mask state in the `free` phase.
	 *
	 * @returns The initial immutable span mask state
	 */
	clear(): SpanMaskState<TInner> {
		return this.#initial
	}

	/**
	 * Returns a fresh packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words when
	 * forcing the opening delimiter or delegating to `inner.bitset`, or undefined while
	 * unconstrained or when `inner` provides none.
	 *
	 * @param state - The current span mask state
	 * @param vocabulary - The model's vocabulary size
	 * @returns A fresh allowed-token bitset, or undefined
	 */
	bitset(state: SpanMaskState<TInner>, vocabulary: number): Uint32Array | undefined {
		this.#checkState(state)
		if (!isNonNegativeInteger(vocabulary) || !isSafeInteger(vocabulary)) {
			throw new InferError(
				`A span mask bitset requires a non-negative safe integer vocabulary size; it received ${String(vocabulary)}.`,
				{ code: 'ARGUMENT', context: { vocabulary } },
			)
		}
		if (state.phase === 'inner') {
			return this.#inner.bitset?.(state.inner, vocabulary)
		}
		if (this.#limit === undefined || state.count < this.#limit) return undefined
		const words = new Uint32Array(Math.ceil(vocabulary / 32))
		const expected = this.#open[state.matched]
		if (expected !== undefined && expected >= 0 && expected < vocabulary) {
			words[expected >>> 5] = (1 << (expected & 31)) >>> 0
		}
		return words
	}

	/**
	 * Masks disallowed token logits in place when forcing the opening delimiter or delegating to the
	 * inner mask; leaves logits unchanged while unconstrained in the `free` phase.
	 *
	 * @param state - The current span mask state
	 * @param logits - Next-token logits modified in place
	 */
	mask(state: SpanMaskState<TInner>, logits: Float32Array): void {
		this.#checkState(state)
		if (state.phase === 'inner') {
			this.#inner.mask(state.inner, logits)
			return
		}
		if (this.#limit === undefined || state.count < this.#limit || logits.length === 0) return
		const expected = this.#open[state.matched]
		for (let id = 0; id < logits.length; id += 1) {
			if (id !== expected) logits[id] = Number.NEGATIVE_INFINITY
		}
	}

	/**
	 * Advances a span mask state by one emitted token id across delimiter matching or inner mask
	 * transitions.
	 *
	 * @param state - The current span mask state
	 * @param token - The emitted token id
	 * @returns The next immutable span mask state
	 */
	advance(state: SpanMaskState<TInner>, token: number): SpanMaskState<TInner> {
		this.#checkState(state)
		if (state.phase === 'inner') {
			const nextInner = this.#inner.advance(state.inner, token)
			if (this.#repeat && nextInner.accepted) {
				return this.#buildFreeState(0, 0, this.#limit !== 0)
			}
			return this.#buildInnerState(nextInner)
		}
		if (this.#limit !== undefined && state.count >= this.#limit) {
			const expected = this.#open[state.matched]
			if (token !== expected) {
				throw new InferError(
					`Token ${String(token)} is disallowed while forcing opening delimiter at offset ${state.matched}; expected ${String(expected)}.`,
					{ code: 'ARGUMENT', context: { token, expected, matched: state.matched } },
				)
			}
		}
		const matchedState = { current: state.matched }
		while (matchedState.current > 0 && this.#open[matchedState.current] !== token) {
			matchedState.current = this.#table[matchedState.current - 1] ?? 0
		}
		if (this.#open[matchedState.current] === token) {
			matchedState.current += 1
		}
		if (matchedState.current === this.#open.length) {
			const initial = this.#inner.clear()
			if (this.#repeat && initial.accepted) {
				return this.#buildFreeState(0, 0, this.#limit !== 0)
			}
			return this.#buildInnerState(initial)
		}
		const nextCount = state.count + 1
		const free = this.#limit === undefined || nextCount < this.#limit
		return this.#buildFreeState(nextCount, matchedState.current, free)
	}

	/**
	 * Returns deterministic forced token ids when completing a limited `free` phase or delegating to
	 * `inner.force`, trimming at the first inner acceptance when `repeat` is `true`.
	 *
	 * @param state - The current span mask state
	 * @returns Deterministic forced token ids, or undefined when sampling must choose
	 */
	force(state: SpanMaskState<TInner>): readonly number[] | undefined {
		this.#checkState(state)
		if (state.phase === 'free') {
			if (this.#limit !== undefined && state.count >= this.#limit) {
				return Object.freeze(this.#open.slice(state.matched))
			}
			return undefined
		}
		if (this.#repeat && state.inner.accepted) return undefined
		const forced = this.#inner.force?.(state.inner)
		if (forced === undefined || forced.length === 0) return undefined
		if (!this.#repeat) return forced
		const cur = { current: state.inner }
		const kept: number[] = []
		for (let index = 0; index < forced.length; index += 1) {
			const token = forced[index]
			if (token === undefined) break
			const next = attempt(() => this.#inner.advance(cur.current, token))
			if (!next.success) break
			kept.push(token)
			cur.current = next.value
			if (cur.current.accepted) break
		}
		return kept.length > 0 ? Object.freeze(kept) : undefined
	}

	// Validates a SpanMaskState and checks that a free-phase match index sits inside `open`.
	#checkState(state: SpanMaskState<TInner>): void {
		if (!isSpanMaskState(state) || (state.phase === 'free' && state.matched >= this.#open.length)) {
			throw new InferError('A span mask requires a valid SpanMaskState.', { code: 'ARGUMENT' })
		}
	}

	// Builds an immutable free-phase SpanMaskState.
	#buildFreeState(count: number, matched: number, free: boolean): SpanMaskState<TInner> {
		return Object.freeze({
			key: `free:${count}:${matched}:${free ? '1' : '0'}`,
			accepted: false,
			free,
			phase: 'free',
			count,
			matched,
		})
	}

	// Builds an immutable inner-phase SpanMaskState wrapping `inner`.
	#buildInnerState(inner: TInner): SpanMaskState<TInner> {
		return Object.freeze({
			key: `inner:${inner.key}`,
			accepted: this.#repeat ? false : inner.accepted,
			free: inner.free,
			phase: 'inner',
			count: 0,
			matched: this.#open.length,
			inner,
		})
	}
}
