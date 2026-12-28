import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	AdapterInterface,
	AdapterManagerInterface,
	AdapterManagerOptions,
	Architecture,
	Digest,
} from '../types.js'
import {
	isArray,
	isFiniteNumber,
	isFunction,
	isObject,
	isRecord,
	isString,
	optionalOption,
	optionFaultToError,
	resolveOptions,
} from '@orkestrel/contract'
import { ADAPTER_RANK_LIMIT, SHA256_PATTERN } from '../constants.js'
import { InferError } from '../errors.js'
import { checkAdapterBinding, renderNumber } from '../helpers.js'
import { isPositiveInteger } from '../validators.js'

/**
 * Manages a live labeled registry of validated LoRA adapters selectable by name on an
 * `InferProvider`.
 *
 * @remarks
 * Every label must be a non-empty trimmed string without `>`, `#`, or `@`. Every adapter added or
 * replaced is validated for shape, finite `scale`, optional binding against `architecture`, and a
 * maximum pair rank of `ADAPTER_RANK_LIMIT` (`ARGUMENT` when exceeded). A manager that holds a
 * `base` refuses an adapter that declares another base, or none, with the `BINDING` code. Mutations
 * through `replace`, `remove`, and `clear` notify the optional `change` hook so owning providers
 * invalidate cached compositions and active bindings safely.
 *
 * @example
 * ```ts
 * const adapters = new AdapterManager({ architecture, base })
 * adapters.add('support', supportAdapter)
 * adapters.list() // ['support']
 * ```
 */
export class AdapterManager implements AdapterManagerInterface {
	readonly #architecture: Architecture | undefined
	readonly #base: Digest | undefined
	readonly #change:
		| ((removed: readonly AdapterInterface[], replacement?: AdapterInterface) => void)
		| undefined
	readonly #entries = new Map<string, AdapterInterface>()

	/**
	 * Creates an adapter manager optionally bound to a decoder architecture and base digest, and
	 * seeded with any initial labeled adapters.
	 *
	 * @param options - Optional architecture, base digest, initial adapters, and change hook
	 */
	constructor(options: AdapterManagerOptions = {}) {
		const resolved = resolveOptions(
			options,
			{
				architecture: optionalOption((value): value is Architecture => isObject(value)),
				base: optionalOption(isString),
				adapters: optionalOption((value): value is Readonly<Record<string, AdapterInterface>> =>
					isRecord(value),
				),
				change: optionalOption((value): value is NonNullable<AdapterManagerOptions['change']> =>
					isFunction(value),
				),
			} satisfies OptionFieldsFor<AdapterManagerOptions>,
			{
				door: 'AdapterManager',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'AdapterManager')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (candidate.base !== undefined && !SHA256_PATTERN.test(candidate.base)) {
						throw new InferError(
							`An adapter manager base binding needs a 64-character lowercase SHA-256 digest; received ${JSON.stringify(candidate.base)}.`,
							{ code: 'ARGUMENT', context: { base: candidate.base } },
						)
					}
				},
			},
		)
		this.#architecture = resolved.architecture
		this.#base = resolved.base
		this.#change = resolved.change
		if (resolved.adapters !== undefined) {
			for (const [label, adapter] of Object.entries(resolved.adapters)) {
				this.add(label, adapter)
			}
		}
	}

	/**
	 * Registers a validated LoRA adapter under a unique label.
	 *
	 * @param label - Non-empty trimmed label without `>`, `#`, or `@`
	 * @param adapter - Validated LoRA adapter bound to the manager's architecture and base
	 */
	add(label: string, adapter: AdapterInterface): void {
		const key = this.#checkLabel(label)
		const valid = this.#checkAdapter(key, adapter)
		if (this.#entries.has(key)) {
			throw new InferError(
				`An adapter manager already holds an adapter named ${JSON.stringify(key)}.`,
				{
					code: 'ARGUMENT',
					context: { adapter: key },
				},
			)
		}
		this.#entries.set(key, valid)
	}

	/**
	 * Atomically replaces an existing registered adapter under `label`.
	 *
	 * @param label - Existing registered label
	 * @param adapter - Replacement LoRA adapter bound to the manager's architecture and base
	 */
	replace(label: string, adapter: AdapterInterface): void {
		const key = this.#checkLabel(label)
		const valid = this.#checkAdapter(key, adapter)
		const previous = this.#entries.get(key)
		if (previous === undefined) {
			throw new InferError(`An adapter manager holds no adapter named ${JSON.stringify(key)}.`, {
				code: 'ARGUMENT',
				context: { adapter: key },
			})
		}
		this.#entries.set(key, valid)
		this.#change?.([previous], valid)
	}

	/**
	 * Removes a registered adapter by label.
	 *
	 * @param label - Registered label to delete
	 * @returns `true` if a binding was removed; `false` otherwise
	 */
	remove(label: string): boolean {
		if (!isString(label)) return false
		const previous = this.#entries.get(label)
		if (previous === undefined) return false
		this.#entries.delete(label)
		this.#change?.([previous], undefined)
		return true
	}

	/**
	 * Looks up a registered adapter by label.
	 *
	 * @param label - Registered label to look up
	 * @returns The bound adapter, or `undefined` when absent
	 */
	get(label: string): AdapterInterface | undefined {
		if (!isString(label)) return undefined
		return this.#entries.get(label)
	}

	/**
	 * Checks whether `label` is registered.
	 *
	 * @param label - Registered label to test
	 * @returns `true` when registered; `false` otherwise
	 */
	has(label: string): boolean {
		if (!isString(label)) return false
		return this.#entries.has(label)
	}

	/**
	 * Lists every registered adapter label in ascending code-unit order.
	 *
	 * @returns Sorted list of registered labels
	 */
	list(): readonly string[] {
		return Array.from(this.#entries.keys()).toSorted()
	}

	/** Removes every registered adapter binding. */
	clear(): void {
		if (this.#entries.size === 0) return
		const previous = Array.from(this.#entries.values())
		this.#entries.clear()
		this.#change?.(previous, undefined)
	}

	// Validates a registered adapter label against whitespace and delimiter rules.
	#checkLabel(label: unknown): string {
		if (
			!isString(label) ||
			label.trim().length === 0 ||
			label !== label.trim() ||
			/[>#@]/.test(label)
		) {
			throw new InferError(
				`An adapter label must be a non-empty trimmed string without '>', '#', or '@'; received ${JSON.stringify(label)}.`,
				{ code: 'ARGUMENT', context: { adapter: label } },
			)
		}
		return label
	}

	// Validates adapter shape, finite scale, and optional architecture/base binding.
	#checkAdapter(label: string, adapter: unknown): AdapterInterface {
		if (!this.#isAdapter(adapter)) {
			throw new InferError(
				`An adapter entry for ${JSON.stringify(label)} must satisfy AdapterInterface.`,
				{ code: 'ARGUMENT', context: { adapter: label } },
			)
		}
		if (!isFiniteNumber(adapter.scale)) {
			throw new InferError(
				`An adapter scale for ${JSON.stringify(label)} must be finite; received ${renderNumber(adapter.scale)}.`,
				{ code: 'ARGUMENT', context: { adapter: label, scale: adapter.scale } },
			)
		}
		if (this.#base !== undefined && adapter.base !== this.#base) {
			throw new InferError(
				adapter.base === undefined
					? `The adapter for ${JSON.stringify(label)} declares no base digest; the manager binds ${JSON.stringify(this.#base)}.`
					: `The adapter for ${JSON.stringify(label)} binds base ${JSON.stringify(adapter.base)}; the manager binds ${JSON.stringify(this.#base)}.`,
				{
					code: 'BINDING',
					context: {
						adapter: label,
						expected: this.#base,
						...(adapter.base === undefined ? {} : { base: adapter.base }),
					},
				},
			)
		}
		if (this.#architecture !== undefined) checkAdapterBinding(adapter, this.#architecture)
		const rank = adapter.pairs.reduce((most, pair) => {
			if (!isRecord(pair) || !isPositiveInteger(pair.rank)) {
				throw new InferError(
					`The adapter for ${JSON.stringify(label)} holds a malformed pair without a positive integer rank.`,
					{ code: 'ARGUMENT', context: { adapter: label } },
				)
			}
			return Math.max(most, pair.rank)
		}, 0)
		if (rank > ADAPTER_RANK_LIMIT) {
			throw new InferError(
				`The adapter for ${JSON.stringify(label)} holds a pair of rank ${renderNumber(rank)}; a registered adapter takes a rank of at most ${renderNumber(ADAPTER_RANK_LIMIT)}.`,
				{ code: 'ARGUMENT', context: { adapter: label, rank, limit: ADAPTER_RANK_LIMIT } },
			)
		}
		return adapter
	}

	// Checks whether a value carries the required AdapterInterface shape.
	#isAdapter(value: unknown): value is AdapterInterface {
		return (
			isObject(value) &&
			'digest' in value &&
			'family' in value &&
			'alpha' in value &&
			'scale' in value &&
			'pairs' in value &&
			isArray(value.pairs) &&
			'scaled' in value &&
			isFunction(value.scaled)
		)
	}
}
