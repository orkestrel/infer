import type { AdapterInterface, AdapterOptions } from '@src/core'
import type { ForwardValue } from './types.js'
import { isArrayBuffer } from '@orkestrel/contract'

/**
 * Projects a live `AdapterInterface` into a plain structured-cloneable `AdapterOptions` record for
 * transfer to a worker thread.
 *
 * @remarks
 * Copies pair descriptors as plain records while retaining each pair's `down` and `up` typed arrays
 * so the caller's adapter remains intact after `postMessage`.
 *
 * @param adapter - The live adapter to project
 * @returns The plain adapter options record
 *
 * @example
 * ```ts
 * const options = adapterToOptions(adapter)
 * options.digest === adapter.digest // true
 * ```
 */
export function adapterToOptions(adapter: AdapterInterface): AdapterOptions {
	return {
		digest: adapter.digest,
		family: adapter.family,
		alpha: adapter.alpha,
		...(adapter.base === undefined ? {} : { base: adapter.base }),
		scale: adapter.scale,
		pairs: adapter.pairs.map((pair) => ({
			name: pair.name,
			layer: pair.layer,
			group: pair.group,
			slot: pair.slot,
			target: pair.target,
			columns: pair.columns,
			rows: pair.rows,
			rank: pair.rank,
			alpha: pair.alpha,
			down: pair.down,
			up: pair.up,
		})),
	}
}

/**
 * Collects the buffers a forward worker transfers with a command's value: the `ArrayBuffer` under
 * each of its arrays, each once.
 *
 * @remarks
 * A logits or feature array gives its own buffer; a round or a prefill result gives each state's
 * and each logits row's, and a round's delta state each window's and matrix's; a cache copy gives
 * each key's and value's rows and its delta state's. A buffer two arrays share is listed once,
 * because a transfer list refuses a repeat, and a `SharedArrayBuffer`, which a transfer cannot
 * move, is left out. An absent value, such as the reply to `restore`, `load`, `shift`, `adapt`, or
 * `destroy`, gives none.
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
