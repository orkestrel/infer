import type { AdapterInterface, AdapterOptions, SectionInterface, SectionOptions } from '@src/core'
import type { BackwardValue, ForwardValue } from './types.js'
import { isArray, isArrayBuffer, isNumber } from '@orkestrel/contract'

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
 * Projects a live `SectionInterface` into a plain structured-cloneable `SectionOptions` record for
 * transfer to a worker thread.
 *
 * @param patch - The live section patch to project
 * @returns The plain section options record
 *
 * @example
 * ```ts
 * const options = sectionToOptions(patch)
 * options.digest === patch.digest // true
 * ```
 */
export function sectionToOptions(patch: SectionInterface): SectionOptions {
	return {
		digest: patch.digest,
		family: patch.family,
		...(patch.base === undefined ? {} : { base: patch.base }),
		entries: patch.entries.map((entry) => ({
			name: entry.name,
			...(entry.layer === undefined ? {} : { layer: entry.layer }),
			target: entry.target,
			rows: entry.rows,
			columns: entry.columns,
			values: entry.values,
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
				: 'logprobs' in value
					? [value.logprobs]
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

/**
 * Collects the buffers a backward worker transfers with a command's value: the `ArrayBuffer` under
 * each returned parameter, adapter, or section `Float32Array`, each once.
 *
 * @param value - The command's value, or undefined for a command that returns none
 * @returns The transferable buffers, in first-seen order
 *
 * @example
 * ```ts
 * collectBackwardBuffers(undefined) // []
 * ```
 */
export function collectBackwardBuffers(value: BackwardValue | undefined): readonly ArrayBuffer[] {
	if (value === undefined || isNumber(value)) return []
	const arrays: readonly Float32Array[] = isArray(value)
		? value.flatMap((state) => [state.values, state.first, state.second])
		: 'pairs' in value
			? value.pairs.flatMap((pair) => [pair.down, pair.up])
			: 'entries' in value
				? value.entries.map((entry) => entry.values)
				: []
	return [...new Set(arrays.map((array) => array.buffer))].filter(isArrayBuffer)
}
