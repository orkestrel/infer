import type { LearnErrorCode, LearnErrorContext, LearnErrorOptions } from './types.js'
import { holds, INTRINSICS, isError, isFunction, isObject } from '@orkestrel/contract'
import { LEARN_ERROR_BRAND, LEARN_ERROR_CODES } from './constants.js'

/**
 * Reports one learn failure under a stable condition code.
 *
 * @remarks
 * Every refusal the reader, the byte sources, the executors, the backbone, and the heads raise
 * arrives as one of these, so a caller branches on `code` rather than on message text. Narrow a
 * caught value with `isLearnError` before reading `code`. The judge raises the `JudgeError` and
 * `JudgeAbortError` classes of `@orkestrel/agent` instead, as `JudgeInterface` promises.
 *
 * @example
 * ```ts
 * const error = new LearnError('The file is not GGUF.', { code: 'FORMAT', context: { offset: 0 } })
 * error.code // 'FORMAT'
 * error.context?.offset // 0
 * ```
 */
export class LearnError extends Error {
	override readonly name = 'LearnError'
	readonly code: LearnErrorCode
	readonly context: LearnErrorContext | undefined

	/**
	 * Creates one classified learn failure.
	 *
	 * @param message - Human-readable description of what failed
	 * @param options - The condition, optional structured context, and optional cause
	 */
	constructor(message: string, options: LearnErrorOptions) {
		super(message, 'cause' in options ? { cause: options.cause } : undefined)
		INTRINSICS.define(this, LEARN_ERROR_BRAND, { value: this })
		this.code = options.code
		this.context = options.context
	}
}

/**
 * Checks whether an unknown value is a learn error.
 *
 * @remarks
 * Recognition requires a native `Error` whose prototype is not `Error.prototype`, an own brand
 * property holding the tested value itself, a declared condition code, and an object, callable, or
 * absent context. It recognizes an error from another installed copy of this package, and refuses a
 * look-alike with the same code and no brand, a proxy over a branded error, and a plain object that
 * only carries the brand.
 *
 * @param value - The value to inspect
 * @returns True if the value is a `LearnError`; false otherwise
 *
 * @example
 * ```ts
 * isLearnError(new LearnError('Destroyed.', { code: 'DESTROYED' })) // true
 * isLearnError(new Error('Destroyed.')) // false
 * ```
 */
export function isLearnError(value: unknown): value is LearnError {
	return holds(() => {
		if (!isError(value) || INTRINSICS.prototype(value) === INTRINSICS.error.prototype) return false
		if (INTRINSICS.describe(value, LEARN_ERROR_BRAND)?.value !== value) return false
		const code: unknown = INTRINSICS.reflect.read(value, 'code')
		const context: unknown = INTRINSICS.reflect.read(value, 'context')
		return (
			LEARN_ERROR_CODES.some((declared) => declared === code) &&
			(context === undefined || isObject(context) || isFunction(context))
		)
	})
}
