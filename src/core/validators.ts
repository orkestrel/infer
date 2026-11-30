import type {
	CacheState,
	DeltaState,
	ForwardResult,
	PrefillResult,
	RoundResult,
	ThreadProgram,
} from './types.js'
import {
	andOf,
	arrayOf,
	holds,
	isArrayBuffer,
	isFiniteNumber,
	isFloat32Array,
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

/**
 * Checks whether a value is a `Float32Array` over an `ArrayBuffer` of its own, such as a forward's
 * fresh result array, rather than over a `SharedArrayBuffer`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a `Float32Array` whose buffer is an `ArrayBuffer`; false otherwise
 *
 * @example
 * ```ts
 * isUnsharedFloat32Array(new Float32Array(4)) // true
 * isUnsharedFloat32Array(new Float32Array(new SharedArrayBuffer(16))) // false
 * ```
 */
export function isUnsharedFloat32Array(value: unknown): value is Float32Array<ArrayBuffer> {
	return holds(() => isFloat32Array(value) && isArrayBuffer(value.buffer))
}

/**
 * Checks whether a value is a delta state record: exactly its `past`, a non-negative integer, and
 * its `windows` and `matrices`, each a list of `Float32Array` copies.
 *
 * @remarks
 * It reads the record's shape, never the arrays' lengths against a base, which a forward's layout
 * fixes.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isDeltaState({ past: 3, windows: [new Float32Array(8)], matrices: [new Float32Array(16)] }) // true
 * isDeltaState({ past: -1, windows: [], matrices: [] }) // false
 * ```
 */
export function isDeltaState(value: unknown): value is DeltaState {
	return recordOf({
		past: isNonNegativeInteger,
		windows: arrayOf(isFloat32Array),
		matrices: arrayOf(isFloat32Array),
	})(value)
}

/**
 * Checks whether a value is a verification forward's result record: exactly its `states` and its
 * `logits`, each a list of `Float32Array` rows.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isForwardResult({ states: [new Float32Array(4)], logits: [new Float32Array(9)] }) // true
 * isForwardResult({ states: [], logits: [[0.5]] }) // false
 * ```
 */
export function isForwardResult(value: unknown): value is ForwardResult {
	return recordOf({
		states: arrayOf(isFloat32Array),
		logits: arrayOf(isFloat32Array),
	})(value)
}

/**
 * Checks whether a value is a verification round's result record: a forward result's `states` and
 * `logits`, and an optional delta `state`, and no other member.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members, `state` absent or a delta state;
 * false otherwise
 *
 * @example
 * ```ts
 * isRoundResult({ states: [], logits: [] }) // true
 * isRoundResult({ states: [], logits: [], state: undefined }) // false
 * ```
 */
export function isRoundResult(value: unknown): value is RoundResult {
	return recordOf(
		{
			states: arrayOf(isFloat32Array),
			logits: arrayOf(isFloat32Array),
			state: isDeltaState,
		},
		['state'],
	)(value)
}

/**
 * Checks whether a value is a prefill's result record: exactly its `states`, a list of
 * `Float32Array` rows, and its `logits`, one `Float32Array` over an `ArrayBuffer` of its own.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isPrefillResult({ states: [new Float32Array(4)], logits: new Float32Array(9) }) // true
 * isPrefillResult({ states: [], logits: [new Float32Array(9)] }) // false
 * ```
 */
export function isPrefillResult(value: unknown): value is PrefillResult {
	return recordOf({
		states: arrayOf(isFloat32Array),
		logits: isUnsharedFloat32Array,
	})(value)
}

/**
 * Checks whether a value is a cache copy record: its `rows`, a positive integer, its `keys` and
 * `values`, each a list of `Float32Array` copies, and an optional delta `delta`, and no other
 * member.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members, `delta` absent or a delta state;
 * false otherwise
 *
 * @example
 * ```ts
 * isCacheState({ rows: 2, keys: [new Float32Array(8)], values: [new Float32Array(8)] }) // true
 * isCacheState({ rows: 0, keys: [], values: [] }) // false
 * ```
 */
export function isCacheState(value: unknown): value is CacheState {
	return recordOf(
		{
			rows: isPositiveInteger,
			keys: arrayOf(isFloat32Array),
			values: arrayOf(isFloat32Array),
			delta: isDeltaState,
		},
		['delta'],
	)(value)
}
