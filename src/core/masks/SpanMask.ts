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
 * Gates an inner `MaskInterface` behind a multi-token opening delimiter sequence, optionally
 * refusing token ids before the delimiter, forcing a conclusion that holds the delimiter at a
 * free-phase token limit, and resetting after each accepted inner span.
 *
 * @remarks
 * Operates as a state machine (`free`, `concluding`, and `inner`) over KMP prefix transitions on
 * `open`. While in `free`, `state.free` is `true` where `refused` is empty, so fast unmasked
 * selection remains active, and `mask` refuses the `refused` ids where it is not. After `limit`
 * free tokens the state is `concluding`: `mask` admits only the next id of `conclusion` and `force`
 * emits the rest of it. A generation that already drew the first ids of `open` there enters the
 * conclusion after those ids, without the text before `open`. The last id of the conclusion, or a
 * delimiter the model completes itself, enters `inner`. When `repeat` is `true`, reaching an accepted
 * inner state transitions back to `free` instead of accepting end-of-generation. Construction
 * refuses an invalid inner mask, an empty or non-integer `open` sequence, a negative or
 * non-integer `limit`, a `conclusion` without `limit` or without exactly one `open`, and a `refused`
 * id that is no non-negative safe integer or that `open` holds, with the `ARGUMENT` code.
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
	readonly #conclusion: readonly number[]
	readonly #refused: ReadonlySet<number>
	readonly #repeat: boolean
	readonly #initial: SpanMaskState<TInner>

	/**
	 * Creates a span mask gating an inner constraint mask behind a delimiter sequence.
	 *
	 * @param options - The inner mask, opening delimiter token ids, optional free-phase limit with the
	 * conclusion it forces, optional refused ids, and repeat switch
	 */
	constructor(options: SpanMaskOptions<TInner>) {
		const resolved = resolveOptions(
			options,
			{
				inner: requiredOption((value): value is MaskInterface<TInner> => isMaskInterface(value)),
				open: requiredOption((value): value is readonly number[] => isArray(value)),
				limit: optionalOption(isNumber),
				conclusion: optionalOption((value): value is readonly number[] => isArray(value)),
				refused: defaultOption((value): value is readonly number[] => isArray(value), []),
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
					const { conclusion, open, refused } = candidate
					if (conclusion !== undefined) {
						if (candidate.limit === undefined) {
							throw new InferError(
								'A span mask forces its conclusion at its limit; it received a conclusion without a limit.',
								{ code: 'ARGUMENT', context: { conclusion } },
							)
						}
						const starts = conclusion.filter((_, start) =>
							open.every((token, offset) => conclusion[start + offset] === token),
						)
						if (
							starts.length !== 1 ||
							!conclusion.every((token) => isNonNegativeInteger(token) && isSafeInteger(token))
						) {
							throw new InferError(
								`A span mask requires a conclusion of non-negative safe integer token ids that holds its open sequence exactly once; it holds it ${starts.length} times.`,
								{ code: 'ARGUMENT', context: { conclusion, open } },
							)
						}
					}
					if (
						!refused.every(
							(token) =>
								isNonNegativeInteger(token) && isSafeInteger(token) && !open.includes(token),
						)
					) {
						throw new InferError(
							'A span mask requires refused token ids that are non-negative safe integers outside its open sequence.',
							{ code: 'ARGUMENT', context: { refused, open } },
						)
					}
				},
			},
		)
		this.#inner = resolved.inner
		this.#open = Object.freeze([...resolved.open])
		this.#table = buildTokenPrefixTable(this.#open)
		this.#limit = resolved.limit
		this.#conclusion = Object.freeze([...(resolved.conclusion ?? this.#open)])
		this.#refused = new Set(resolved.refused)
		this.#repeat = resolved.repeat
		this.#initial = this.#count(0, 0)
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
	 * Returns a fresh initial span mask state in the `free` phase, or in the `concluding` phase with a
	 * `limit` of 0.
	 *
	 * @returns The initial immutable span mask state
	 */
	clear(): SpanMaskState<TInner> {
		return this.#initial
	}

	/**
	 * Returns a fresh packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words when
	 * forcing the conclusion, refusing the `refused` ids while free, or delegating to `inner.bitset`,
	 * or undefined while unconstrained or when `inner` provides none.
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
		if (state.phase === 'free' && this.#refused.size === 0) return undefined
		const words = new Uint32Array(Math.ceil(vocabulary / 32))
		if (state.phase === 'concluding') {
			const expected = this.#conclusion[state.position]
			if (expected !== undefined && expected < vocabulary) {
				words[expected >>> 5] = (1 << (expected & 31)) >>> 0
			}
			return words
		}
		words.fill(0xffffffff)
		if (vocabulary % 32 !== 0) words[words.length - 1] = 2 ** (vocabulary % 32) - 1
		for (const id of this.#refused) {
			if (id >= vocabulary) continue
			words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
		}
		return words
	}

	/**
	 * Masks disallowed token logits in place when forcing the conclusion, refusing the `refused` ids in
	 * the `free` phase, or delegating to the inner mask.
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
		if (state.phase === 'free') {
			for (const id of this.#refused) {
				if (id < logits.length) logits[id] = Number.NEGATIVE_INFINITY
			}
			return
		}
		const expected = this.#conclusion[state.position]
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
			return this.#enter(this.#inner.advance(state.inner, token))
		}
		if (state.phase === 'concluding') {
			const expected = this.#conclusion[state.position]
			if (token !== expected) {
				throw new InferError(
					`Token ${String(token)} is disallowed while forcing the conclusion at offset ${state.position}; expected ${String(expected)}.`,
					{ code: 'ARGUMENT', context: { token, expected, position: state.position } },
				)
			}
			const position = state.position + 1
			return position < this.#conclusion.length
				? this.#buildConcludingState(state.count, position)
				: this.#enter(this.#inner.clear())
		}
		const matchedState = { current: state.matched }
		while (matchedState.current > 0 && this.#open[matchedState.current] !== token) {
			matchedState.current = this.#table[matchedState.current - 1] ?? 0
		}
		if (this.#open[matchedState.current] === token) {
			matchedState.current += 1
		}
		return matchedState.current === this.#open.length
			? this.#enter(this.#inner.clear())
			: this.#count(state.count + 1, matchedState.current)
	}

	/**
	 * Returns deterministic forced token ids when concluding a limited `free` phase or delegating to
	 * `inner.force`, trimming at the first inner acceptance when `repeat` is `true`.
	 *
	 * @param state - The current span mask state
	 * @returns Deterministic forced token ids, or undefined when sampling must choose
	 */
	force(state: SpanMaskState<TInner>): readonly number[] | undefined {
		this.#checkState(state)
		if (state.phase === 'free') return undefined
		if (state.phase === 'concluding') return Object.freeze(this.#conclusion.slice(state.position))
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

	// Validates a SpanMaskState and checks that its free-phase or concluding-phase index sits inside
	// the sequence it reads.
	#checkState(state: SpanMaskState<TInner>): void {
		if (
			!isSpanMaskState(state) ||
			(state.phase === 'free' && state.matched >= this.#open.length) ||
			(state.phase === 'concluding' && state.position >= this.#conclusion.length)
		) {
			throw new InferError('A span mask requires a valid SpanMaskState.', { code: 'ARGUMENT' })
		}
	}

	// Builds the state after `count` free tokens, the last `matched` of them ids of `open`; at the limit
	// that is the conclusion, after the ids of `open` the model already drew.
	#count(count: number, matched: number): SpanMaskState<TInner> {
		if (this.#limit !== undefined && count >= this.#limit) {
			const start = this.#conclusion.findIndex((_, index) =>
				this.#open.every((token, offset) => this.#conclusion[index + offset] === token),
			)
			return this.#buildConcludingState(count - matched, matched === 0 ? 0 : start + matched)
		}
		const free = this.#refused.size === 0
		return Object.freeze({
			key: `free:${count}:${matched}:${free ? '1' : '0'}`,
			accepted: false,
			free,
			phase: 'free',
			count,
			matched,
		})
	}

	// Enters the inner mask at `inner`, or returns to the free phase where a repeating span is accepted.
	#enter(inner: TInner): SpanMaskState<TInner> {
		return this.#repeat && inner.accepted ? this.#count(0, 0) : this.#buildInnerState(inner)
	}

	// Builds an immutable concluding-phase SpanMaskState.
	#buildConcludingState(count: number, position: number): SpanMaskState<TInner> {
		return Object.freeze({
			key: `concluding:${count}:${position}`,
			accepted: false,
			free: false,
			phase: 'concluding',
			count,
			position,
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
