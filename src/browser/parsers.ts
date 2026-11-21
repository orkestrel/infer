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
