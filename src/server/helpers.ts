import type { ForwardValue } from './types.js'
import { isArrayBuffer } from '@orkestrel/contract'

/**
 * Collects the buffers a forward worker transfers with a command's value: the `ArrayBuffer` under
 * each of its arrays, each once.
 *
 * @remarks
 * A logits or feature array gives its own buffer; a round or a prefill result gives each state's
 * and each logits row's, and a round's delta state each window's and matrix's; a cache copy gives
 * each key's and value's rows and its delta state's. A buffer two arrays share is listed once, since
 * a transfer list refuses a repeat, and a `SharedArrayBuffer`, which a transfer cannot move, is left
 * out. An absent value gives none.
 *
 * @param value - The command's value, or undefined for a command that returns none
 * @returns The buffers, in the order their arrays first appear
 *
 * @example
 * ```ts
 * const logits = new Float32Array(9)
 * collectForwardBuffers(logits) // [logits.buffer]
 * collectForwardBuffers(undefined) // []
 * ```
 */
export function collectForwardBuffers(value: ForwardValue | undefined): readonly ArrayBuffer[] {
	const arrays: readonly Float32Array[] =
		value === undefined
			? []
			: value instanceof Float32Array
				? [value]
				: 'keys' in value
					? [
							...value.keys,
							...value.values,
							...(value.delta?.windows ?? []),
							...(value.delta?.matrices ?? []),
						]
					: [
							...value.states,
							...(value.logits instanceof Float32Array ? [value.logits] : value.logits),
							...('state' in value ? (value.state?.windows ?? []) : []),
							...('state' in value ? (value.state?.matrices ?? []) : []),
						]
	return [...new Set(arrays.map((array) => array.buffer))].filter(isArrayBuffer)
}
