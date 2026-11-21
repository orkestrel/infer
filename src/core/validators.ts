import type { ThreadProgram } from './types.js'
import {
	andOf,
	arrayOf,
	isFiniteNumber,
	isInteger,
	isNonEmptyString,
	isNonNegativeInteger,
	isNull,
	isNumber,
	isSafeInteger,
	isUndefined,
	recordOf,
} from '@orkestrel/contract'
import { JINJA_COMPARISONS, SEED_LIMIT } from './constants.js'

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
 * Checks whether a value is a sampler seed: an integer from 0 to `SEED_LIMIT`.
 *
 * @param value - The value to inspect
 * @returns True if the value is an integer from 0 to 2³² − 1; false otherwise
 *
 * @example
 * ```ts
 * isSeed(7) // true
 * isSeed(2 ** 32) // false
 * ```
 */
export function isSeed(value: unknown): value is number {
	return isInteger(value) && value >= 0 && value <= SEED_LIMIT
}

/**
 * Checks whether a value is a sampler temperature: a finite number of at least 0.
 *
 * @param value - The value to inspect
 * @returns True if the value is finite and at least 0; false otherwise
 *
 * @example
 * ```ts
 * isTemperature(0.8) // true
 * isTemperature(-0.5) // false
 * ```
 */
export function isTemperature(value: unknown): value is number {
	return isFiniteNumber(value) && value >= 0
}

/**
 * Checks whether a value is a top-p threshold: a number above 0 and at most 1.
 *
 * @param value - The value to inspect
 * @returns True if the value is above 0 and at most 1; false otherwise
 *
 * @example
 * ```ts
 * isTopP(0.9) // true
 * isTopP(0) // false
 * ```
 */
export function isTopP(value: unknown): value is number {
	return isPositiveNumber(value) && value <= 1
}

/**
 * Checks whether a value is a stop string: a string of at least one character in well-formed
 * UTF-16.
 *
 * @remarks
 * `buildCompletion` and `checkProviderOptions` refuse each stop string this returns false for.
 *
 * @param value - The value to inspect
 * @returns True if the value is a non-empty string that holds no lone surrogate; false otherwise
 *
 * @example
 * ```ts
 * isStop('\nUser:') // true
 * isStop('\uD800') // false
 * ```
 */
export function isStop(value: unknown): value is string {
	return isNonEmptyString(value) && value.isWellFormed()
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
	return arrayOf(andOf(isNonNegativeInteger, isSafeInteger))(value)
}

/**
 * Checks whether a value is a thread program record: exactly one own member, `source`, holding a
 * non-empty string.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record whose only member is a non-empty `source` string; false
 * otherwise
 *
 * @example
 * ```ts
 * isThreadProgram({ source: 'function serveThread(setup, post) {}' }) // true
 * isThreadProgram({ source: '', name: 'fit' }) // false
 * ```
 */
export function isThreadProgram(value: unknown): value is ThreadProgram {
	return recordOf({ source: isNonEmptyString })(value)
}

/**
 * Checks whether a value is one of the comparison operators Jinja writes as one operator token.
 *
 * @param value - The value to inspect
 * @returns True if the value is a member of `JINJA_COMPARISONS`; false otherwise
 *
 * @example
 * ```ts
 * isJinjaComparison('<=') // true
 * isJinjaComparison('in') // false
 * ```
 */
export function isJinjaComparison(value: unknown): value is (typeof JINJA_COMPARISONS)[number] {
	return JINJA_COMPARISONS.some((operator) => operator === value)
}
