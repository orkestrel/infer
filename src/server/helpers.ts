import type { BackwardValue } from './types.js'
import type { GraphicsDeviceOptions, HostReading } from '@src/core'
import { isArray, isArrayBuffer, isNumber } from '@orkestrel/contract'
import { readHostSimd, resolveThreadSize } from '@src/core'
import { availableParallelism, totalmem } from 'node:os'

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
		? value.flatMap((item) =>
				'values' in item
					? item.compensation === undefined
						? [item.values, item.first, item.second]
						: [item.values, item.first, item.second, item.compensation]
					: 'losses' in item && item.losses !== undefined
						? [item.losses]
						: [],
			)
		: 'losses' in value
			? value.losses === undefined
				? []
				: [value.losses]
			: 'pairs' in value
				? value.pairs.flatMap((pair) => [pair.down, pair.up])
				: 'entries' in value
					? value.entries.map((entry) => entry.values)
					: []
	return [...new Set(arrays.map((array) => array.buffer))].filter(isArrayBuffer)
}

/**
 * Reads what a Node process offers a generation: its threads, isolation, WebAssembly SIMD, and
 * memory.
 *
 * @remarks
 * Synchronous: it reads `availableParallelism()` and `totalmem()` and probes the kernel modules,
 * and it holds no graphics device, so the reading carries none. `threads` is `resolveThreadSize`
 * over the logical processors, `isolated` is whether `SharedArrayBuffer` exists, and `simd` is
 * `'relaxed'` where the relaxed kernel validates, `'fixed'` where only the fixed-width kernel does,
 * and `'none'` otherwise.
 *
 * @param _options - The device options a browser reading takes; a Node reading holds no device
 * @returns The process's reading
 *
 * @example
 * ```ts
 * const reading = readNodeHost()
 * reading.threads >= 1 // true
 * ```
 */
export function readNodeHost(_options?: GraphicsDeviceOptions): HostReading {
	const simd = readHostSimd()
	return {
		threads: resolveThreadSize(undefined, availableParallelism()),
		isolated: typeof SharedArrayBuffer === 'function',
		simd,
		memory: totalmem(),
	}
}
