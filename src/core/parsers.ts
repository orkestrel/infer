import type { UTF8Lead } from './types.js'
import { CONTENT_RANGE_PATTERN } from './constants.js'

/**
 * Parses a `Content-Range` header of a satisfied byte-range response.
 *
 * @param value - The header's value, or null when the response carries none
 * @returns The first byte, the last byte, and the file's length, or undefined when the value is
 * absent, malformed, or names a range outside the length
 *
 * @example
 * ```ts
 * parseContentRange('bytes 0-3/100') // [0, 3, 100]
 * parseContentRange('bytes 5-3/100') // undefined
 * ```
 */
export function parseContentRange(
	value: string | null,
): readonly [first: number, last: number, size: number] | undefined {
	const match = value === null ? null : CONTENT_RANGE_PATTERN.exec(value.trim())
	if (match === null) return undefined
	const [first, last, size] = [match[1], match[2], match[3]].map((part) => Number(part))
	if (first === undefined || last === undefined || size === undefined) return undefined
	if (![first, last, size].every((number) => Number.isSafeInteger(number))) return undefined
	return first <= last && last < size ? [first, last, size] : undefined
}

/**
 * Parses text as Go's `strconv.ParseInt` parses a base-10 integer of 64 bits: an optional sign and
 * decimal digits, from −2⁶³ to 2⁶³ − 1.
 *
 * @remarks
 * The number returned is the nearest 64-bit float, so an integer past 2⁵³ in size loses its low
 * digits.
 *
 * @param text - The text
 * @returns The integer, or undefined where `ParseInt` returns an error
 *
 * @example
 * ```ts
 * parseGoInteger('+007') // 7
 * parseGoInteger('7.0') // undefined
 * ```
 */
export function parseGoInteger(text: string): number | undefined {
	if (!/^[+-]?[0-9]+$/.test(text)) return undefined
	const value = BigInt(text)
	return value >= -(2n ** 63n) && value < 2n ** 63n ? Number(value) : undefined
}

/**
 * Parses text as Go's `strconv.ParseFloat` parses a 64-bit float: a decimal or a hexadecimal
 * number, or an infinity or NaN by name, refusing a finite number past the 64-bit range.
 *
 * @remarks
 * A decimal is an optional sign, digits with an optional fraction or a fraction alone, and an
 * optional exponent. A hexadecimal number is `0x` with digits and an optional fraction, and a
 * required binary `p` exponent. `inf` and `infinity`, in any letter case, take an optional sign, and
 * `nan` takes none. A finite number whose value rounds past the range, where Go returns `ErrRange`,
 * parses to undefined. Go's underscores between the digits of a hexadecimal number are refused.
 *
 * @param text - The text
 * @returns The number, or undefined where `ParseFloat` returns an error
 *
 * @example
 * ```ts
 * parseGoFloat('-Infinity') // -Infinity
 * parseGoFloat('1e400') // undefined
 * ```
 */
export function parseGoFloat(text: string): number | undefined {
	if (/^[+-]?(?:inf|infinity)$/i.test(text)) return text.startsWith('-') ? -Infinity : Infinity
	if (/^nan$/i.test(text)) return Number.NaN
	if (/^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/.test(text)) {
		const value = Number(text)
		return Number.isFinite(value) ? value : undefined
	}
	const match = /^([+-]?)0[xX]([0-9a-fA-F]*)(?:\.([0-9a-fA-F]*))?[pP]([+-]?[0-9]+)$/.exec(text)
	const whole = match?.[2] ?? ''
	const fraction = match?.[3] ?? ''
	if (match === null || whole.length + fraction.length === 0) return undefined
	const value =
		Number(BigInt(`0x${whole}${fraction}`)) * 2 ** (Number(match[4]) - 4 * fraction.length)
	if (!Number.isFinite(value)) return undefined
	return match[1] === '-' ? -value : value
}

/**
 * Parses the satisfied range a byte-range response answers with: its `Content-Range`, read as
 * `parseContentRange` reads it, when its status is `206`.
 *
 * @param response - The response
 * @returns The first byte, the last byte, and the file's length, or undefined when the status is not
 * `206` or the header is absent, malformed, or names a range outside the length
 *
 * @example
 * ```ts
 * parseRangeResponse(new Response(null, { status: 206, headers: { 'content-range': 'bytes 0-0/100' } })) // [0, 0, 100]
 * ```
 */
export function parseRangeResponse(
	response: Response,
): readonly [first: number, last: number, size: number] | undefined {
	return response.status === 206
		? parseContentRange(response.headers.get('content-range'))
		: undefined
}

/**
 * Parses a UTF-8 lead byte into its continuation count, the range of its next byte, and whether it
 * opens a surrogate pair.
 *
 * @param byte - The byte
 * @returns The lead's description, or `undefined` for a byte that opens no multi-byte character
 *
 * @example
 * ```ts
 * parseUTF8Lead(0xc3) // [1, 0x80, 0xbf, false]
 * ```
 */
export function parseUTF8Lead(byte: number): UTF8Lead | undefined {
	if (byte >= 0xc2 && byte <= 0xdf) return [1, 0x80, 0xbf, false]
	if (byte === 0xe0) return [2, 0xa0, 0xbf, false]
	if ((byte >= 0xe1 && byte <= 0xec) || byte === 0xee || byte === 0xef) {
		return [2, 0x80, 0xbf, false]
	}
	if (byte === 0xed) return [2, 0x80, 0x9f, false]
	if (byte === 0xf0) return [3, 0x90, 0xbf, true]
	if (byte >= 0xf1 && byte <= 0xf3) return [3, 0x80, 0xbf, true]
	if (byte === 0xf4) return [3, 0x80, 0x8f, true]
	return undefined
}
