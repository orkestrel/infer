import type { OptionFieldsFor } from '@orkestrel/contract'
import type { AnswerMaskOptions, MaskInterface, MaskState, TokenizerInterface } from '../types.js'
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
 * Refuses the token ids that would leave an answer empty, such as the end tokens, until a token with
 * visible text is drawn, and then admits every id.
 *
 * @remarks
 * `state.key` is `owed` until a token opens the answer, and `open` after it. A token opens the answer
 * when its own bytes decode to text that is not all white space, control characters, and ignorable
 * code points, so an admitted tool tag opens it. An empty `refused` starts `open`. Construction
 * refuses a missing tokenizer and a `refused` entry that is no non-negative safe integer with the
 * `ARGUMENT` code.
 *
 * @example
 * ```ts
 * const mask = new AnswerMask({ tokenizer, refused: tokenizer.ends })
 * mask.advance(mask.clear(), tokenizer.encode('Paris')[0] ?? 0).key // 'open'
 * ```
 */
export class AnswerMask implements MaskInterface {
	static readonly #decoder = new TextDecoder()
	static readonly #owed: MaskState = Object.freeze({ key: 'owed', accepted: false, free: false })
	static readonly #open: MaskState = Object.freeze({ key: 'open', accepted: true, free: true })
	readonly #tokenizer: TokenizerInterface
	readonly #refused: ReadonlySet<number>

	/**
	 * Creates an answer mask over a tokenizer.
	 *
	 * @param options - The tokenizer and the token ids refused until the answer has visible text
	 */
	constructor(options: AnswerMaskOptions) {
		const resolved = resolveOptions(
			options,
			{
				tokenizer: requiredOption(
					(value): value is TokenizerInterface => isObject(value) && 'bytes' in value,
				),
				refused: requiredOption((value): value is readonly number[] => isArray(value)),
			} satisfies OptionFieldsFor<AnswerMaskOptions>,
			{
				door: 'AnswerMask',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'AnswerMask')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (!candidate.refused.every((id) => isNonNegativeInteger(id) && isSafeInteger(id))) {
						throw new InferError(
							'An answer mask requires refused token ids that are non-negative safe integers.',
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
	 * Returns the state an answer starts in: `owed`, or `open` where the mask refuses nothing.
	 *
	 * @returns The initial immutable mask state
	 */
	clear(): MaskState {
		return this.#refused.size === 0 ? AnswerMask.#open : AnswerMask.#owed
	}

	/**
	 * Masks the refused token logits in place while the answer is owed; leaves logits unchanged after
	 * it opens.
	 *
	 * @param state - The current mask state
	 * @param logits - Next-token logits modified in place
	 */
	mask(state: MaskState, logits: Float32Array): void {
		if (this.#isOpen(state)) return
		for (const id of this.#refused) {
			if (id < logits.length) logits[id] = Number.NEGATIVE_INFINITY
		}
	}

	/**
	 * Advances a state by one emitted token id, opening the answer at the first visible text.
	 *
	 * @param state - The current mask state
	 * @param token - The emitted token id
	 * @returns The next immutable mask state
	 */
	advance(state: MaskState, token: number): MaskState {
		if (this.#isOpen(state)) return AnswerMask.#open
		const text = AnswerMask.#decoder.decode(this.#tokenizer.bytes(token))
		return /[^\s\p{Cc}\p{Default_Ignorable_Code_Point}]/u.test(text)
			? AnswerMask.#open
			: AnswerMask.#owed
	}

	/**
	 * Returns a fresh packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words while the
	 * answer is owed, or undefined after it opens.
	 *
	 * @param state - The current mask state
	 * @param vocabulary - The model's vocabulary size
	 * @returns A fresh allowed-token bitset, or undefined
	 */
	bitset(state: MaskState, vocabulary: number): Uint32Array | undefined {
		if (!isNonNegativeInteger(vocabulary) || !isSafeInteger(vocabulary)) {
			throw new InferError(
				`An answer mask bitset requires a non-negative safe integer vocabulary size; it received ${String(vocabulary)}.`,
				{ code: 'ARGUMENT', context: { vocabulary } },
			)
		}
		if (this.#isOpen(state)) return undefined
		const words = new Uint32Array(Math.ceil(vocabulary / 32)).fill(0xffffffff)
		if (vocabulary % 32 !== 0) words[words.length - 1] = 2 ** (vocabulary % 32) - 1
		for (const id of this.#refused) {
			if (id >= vocabulary) continue
			words[id >>> 5] = (words[id >>> 5] ?? 0) & ~(1 << (id & 31))
		}
		return words
	}

	// Refuses a state this mask never builds, and returns whether the answer is open.
	#isOpen(state: MaskState): boolean {
		if (!isMaskState(state) || (state.key !== 'owed' && state.key !== 'open')) {
			throw new InferError('An answer mask requires a state its clear or advance built.', {
				code: 'ARGUMENT',
			})
		}
		return state.key === 'open'
	}
}
