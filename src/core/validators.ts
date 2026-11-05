import { attempt } from '@orkestrel/contract'

/**
 * Recognizes native abort signals through their platform brand.
 * @example Recognize a signal
 * ```ts
 * import { isDecisionModelSignal } from '@orkestrel/learn'
 *
 * isDecisionModelSignal(new AbortController().signal) // true
 * ```
 */
export function isDecisionModelSignal(value: unknown): value is AbortSignal {
	return attempt(() => Reflect.get(AbortSignal.prototype, 'aborted', value)).success
}
