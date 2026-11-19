import { isArray, isNonNegativeInteger, isNull, isNumber, isUndefined } from '@orkestrel/contract'

/**
 * Checks whether a value is absent from a JSON document: `undefined` or `null`.
 *
 * @param value - The value to inspect
 * @returns True if the value is `undefined` or `null`; false otherwise
 *
 * @example
 * ```ts
 * isAbsent(null) // true
 * isAbsent(0) // false
 * ```
 */
export function isAbsent(value: unknown): value is null | undefined {
	return isUndefined(value) || isNull(value)
}

/**
 * Checks whether a value is a safe integer above zero.
 *
 * @param value - The value to inspect
 * @returns True if the value is a positive safe integer; false otherwise
 *
 * @example
 * ```ts
 * isPositiveInteger(576) // true
 * isPositiveInteger(0) // false
 * ```
 */
export function isPositiveInteger(value: unknown): value is number {
	return isNumber(value) && Number.isSafeInteger(value) && value > 0
}

/**
 * Checks whether a value is a finite number above zero.
 *
 * @param value - The value to inspect
 * @returns True if the value is finite and positive; false otherwise
 *
 * @example
 * ```ts
 * isPositiveNumber(1e-5) // true
 * isPositiveNumber(Infinity) // false
 * ```
 */
export function isPositiveNumber(value: unknown): value is number {
	return isNumber(value) && Number.isFinite(value) && value > 0
}

/**
 * Checks whether a value is a list of non-negative safe integers.
 *
 * @param value - The value to inspect
 * @returns True if the value is an array whose every element is a non-negative safe integer; false
 * otherwise
 *
 * @example
 * ```ts
 * isIntegerList([576, 49152]) // true
 * isIntegerList([1.5]) // false
 * ```
 */
export function isIntegerList(value: unknown): value is readonly number[] {
	return (
		isArray(value) &&
		value.every((element) => isNonNegativeInteger(element) && Number.isSafeInteger(element))
	)
}
