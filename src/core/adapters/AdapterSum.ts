import type {
	AdapterInterface,
	AdapterMember,
	AdapterPair,
	ArchitectureFamily,
	Digest,
} from '../types.js'
import { isArray, isFiniteNumber, isObject, pickDefined } from '@orkestrel/contract'
import { ADAPTER_RANK_LIMIT, ADAPTER_TARGETS, SHA256_START, UTF8_ENCODER } from '../constants.js'
import { InferError } from '../errors.js'
import {
	checkAdapterOptions,
	finishSHA256,
	joinBytes,
	quoteFaultText,
	renderNumber,
	updateSHA256,
} from '../helpers.js'
import { isPositiveNumber } from '../validators.js'
import { Adapter } from './Adapter.js'

/**
 * Composes LoRA adapters into one immutable adapter whose effect equals the weighted sum of its
 * active members, and holds no weight copy of its own.
 *
 * @remarks
 * Construction validates every adapter, drops the zero-scale ones, and sorts the rest by `digest`.
 * A target one member touches keeps that member's rank and takes `alpha = pair.alpha *
 * member.scale`. A target several members touch concatenates their ranks and takes `alpha = rank`.
 * Each `down` and `up` read builds its array from the members, so a caller that reads one
 * repeatedly keeps the array. A list whose every scale is zero makes a sum with no pairs, which
 * changes nothing.
 *
 * `digest` hashes the family, the base, and each sorted member's digest and scale. `base` is present
 * only when every active member declares it. `scale` and `alpha` are `1`. `buildAdapterSum` returns
 * one for two or more active adapters.
 *
 * @example
 * ```ts
 * const sum = new AdapterSum([first.scaled(0.5), second])
 * sum.members.length // 2
 * ```
 */
export class AdapterSum implements AdapterInterface {
	static readonly #views = new WeakMap<
		readonly AdapterInterface[],
		readonly [source: AdapterSum, scale: number]
	>()
	readonly #digest: Digest
	readonly #family: ArchitectureFamily
	readonly #base: Digest | undefined
	readonly #scale: number
	readonly #pairs: readonly AdapterPair[]
	readonly #members: readonly AdapterMember[]

	/**
	 * Creates the canonical sum of the adapters.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code for a value that is not a non-empty array of adapters, a
	 * negative or non-finite scale, a repeated digest, two or more active adapters whose highest pair
	 * ranks total more than `ADAPTER_RANK_LIMIT`, or a scaled weight that is not finite. Thrown with
	 * the `BINDING` code for mismatched families, conflicting base digests, or mismatched shapes on
	 * one target, and with the `UNSUPPORTED` code for a pair carrying `experts`.
	 *
	 * @param adapters - The LoRA adapters to sum, each at its own scale
	 */
	constructor(adapters: readonly AdapterInterface[]) {
		const view = AdapterSum.#views.get(adapters)
		if (view !== undefined) {
			const [source, scale] = view
			AdapterSum.#views.delete(adapters)
			this.#digest = source.#digest
			this.#family = source.#family
			this.#base = source.#base
			this.#scale = scale === 0 ? 0 : scale
			this.#pairs = source.#pairs
			this.#members = source.#members
			Object.freeze(this)
			return
		}
		this.#family = AdapterSum.#check(adapters)
		const active = adapters
			.filter((adapter) => adapter.scale !== 0)
			.toSorted((left, right) =>
				left.digest < right.digest ? -1 : left.digest > right.digest ? 1 : 0,
			)
		const rank = active.reduce(
			(total, member) => total + member.pairs.reduce((most, pair) => Math.max(most, pair.rank), 0),
			0,
		)
		if (active.length > 1 && rank > ADAPTER_RANK_LIMIT) {
			throw new InferError(
				`Composing adapters takes a combined rank of at most ${renderNumber(ADAPTER_RANK_LIMIT)}; the active adapters total ${renderNumber(rank)}.`,
				{ code: 'ARGUMENT', context: { rank, limit: ADAPTER_RANK_LIMIT } },
			)
		}
		const base = active[0]?.base
		this.#base = active.every((member) => member.base === base) ? base : undefined
		this.#scale = 1
		this.#members = Object.freeze(
			active.map(({ digest, scale }) => Object.freeze({ digest, scale })),
		)
		this.#digest = AdapterSum.#hash(this.#family, this.#base, this.#members)
		this.#pairs = AdapterSum.#build(active)
		Object.freeze(this)
	}

	get digest(): Digest {
		return this.#digest
	}

	get family(): ArchitectureFamily {
		return this.#family
	}

	get alpha(): number {
		return 1
	}

	get base(): Digest | undefined {
		return this.#base
	}

	get scale(): number {
		return this.#scale
	}

	get pairs(): readonly AdapterPair[] {
		return this.#pairs
	}

	get members(): readonly AdapterMember[] {
		return this.#members
	}

	/**
	 * Returns an immutable view of the sum with another finite scale, sharing its pairs.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code when `scale` is not a finite number.
	 *
	 * @param scale - The finite scale multiplier
	 * @returns The scaled sum
	 *
	 * @example
	 * ```ts
	 * const halved = sum.scaled(0.5)
	 * halved.pairs === sum.pairs // true
	 * ```
	 */
	scaled(scale: number): AdapterInterface {
		if (!isFiniteNumber(scale)) {
			throw new InferError(`An adapter needs a finite scale; it received ${renderNumber(scale)}.`, {
				code: 'ARGUMENT',
				context: { scale },
			})
		}
		const key: readonly AdapterInterface[] = []
		AdapterSum.#views.set(key, [this, scale])
		return new AdapterSum(key)
	}

	// Trusts only unfrozen-free direct Adapter or AdapterSum instances with zero own keys.
	static #isTrusted(adapter: AdapterInterface): boolean {
		const prototype: unknown = Object.getPrototypeOf(adapter)
		return (
			(prototype === Adapter.prototype || prototype === AdapterSum.prototype) &&
			Reflect.ownKeys(adapter).length === 0
		)
	}

	// Validates every adapter, the zero-scale ones too, and returns the family they share.
	static #check(adapters: readonly AdapterInterface[]): ArchitectureFamily {
		const family = isArray(adapters) ? adapters[0]?.family : undefined
		if (family === undefined) {
			throw new InferError('Composing adapters requires a non-empty array of adapters.', {
				code: 'ARGUMENT',
			})
		}
		const digests = new Set<Digest>()
		const bases = new Set<Digest>()
		const shapes = new Map<string, readonly [columns: number, rows: number]>()
		for (const adapter of adapters) {
			if (!isObject(adapter)) {
				throw new InferError('Each composed adapter must be an object.', { code: 'ARGUMENT' })
			}
			if (!AdapterSum.#isTrusted(adapter)) {
				checkAdapterOptions({
					digest: adapter.digest,
					family: adapter.family,
					alpha: adapter.alpha,
					pairs: adapter.pairs,
					scale: adapter.scale,
					...pickDefined({ base: adapter.base, members: adapter.members }),
				})
			}
			if (!isFiniteNumber(adapter.scale) || adapter.scale < 0) {
				throw new InferError(
					`Composing adapters requires non-negative finite scales; received ${renderNumber(adapter.scale)}.`,
					{ code: 'ARGUMENT', context: { digest: adapter.digest, scale: adapter.scale } },
				)
			}
			if (digests.has(adapter.digest)) {
				throw new InferError(
					`Composing adapters refuses repeated digest ${quoteFaultText(adapter.digest)}.`,
					{ code: 'ARGUMENT', context: { digest: adapter.digest } },
				)
			}
			digests.add(adapter.digest)
			if (adapter.family !== family) {
				throw new InferError(
					`Composing adapters refuses mismatched families: ${quoteFaultText(family)} and ${quoteFaultText(adapter.family)}.`,
					{ code: 'BINDING', context: { expected: family, family: adapter.family } },
				)
			}
			if (adapter.base !== undefined) {
				const [expected = adapter.base] = bases
				if (adapter.base !== expected) {
					throw new InferError(
						`Composing adapters refuses conflicting base digests: ${quoteFaultText(expected)} and ${quoteFaultText(adapter.base)}.`,
						{ code: 'BINDING', context: { expected, base: adapter.base } },
					)
				}
				bases.add(adapter.base)
			}
			for (const pair of adapter.pairs) {
				if (pair.experts !== undefined) {
					throw new InferError(
						`Composing adapters does not support 3D expert LoRA pair ${quoteFaultText(pair.name)}.`,
						{ code: 'UNSUPPORTED', context: { name: pair.name, experts: pair.experts } },
					)
				}
				const shape = shapes.get(pair.name)
				if (shape === undefined) {
					shapes.set(pair.name, [pair.columns, pair.rows])
				} else if (shape[0] !== pair.columns || shape[1] !== pair.rows) {
					throw new InferError(
						`Composing adapters refuses mismatched shapes for ${quoteFaultText(pair.name)}: [${shape[0]}, ${shape[1]}] and [${pair.columns}, ${pair.rows}].`,
						{
							code: 'BINDING',
							context: {
								name: pair.name,
								expected: shape,
								dimensions: [pair.columns, pair.rows],
							},
						},
					)
				}
			}
		}
		return family
	}

	// Hashes the family, the base, and the sorted members into the sum's digest.
	static #hash(
		family: ArchitectureFamily,
		base: Digest | undefined,
		members: readonly AdapterMember[],
	): Digest {
		const head = [
			UTF8_ENCODER.encode('orkestrel.compose.v1\0'),
			UTF8_ENCODER.encode(family),
			Uint8Array.of(0),
			base === undefined
				? Uint8Array.of(0)
				: joinBytes([Uint8Array.of(1), UTF8_ENCODER.encode(base)]),
		]
		const body = members.flatMap(({ digest, scale }) => {
			const bytes = new Uint8Array(8)
			new DataView(bytes.buffer).setFloat64(0, scale, true)
			return [UTF8_ENCODER.encode(digest), bytes]
		})
		return finishSHA256(
			[...head, ...body].reduce((state, bytes) => updateSHA256(state, bytes), SHA256_START),
		)
	}

	// Groups the members' pairs by target and orders the summed pairs by layer, then target.
	static #build(active: readonly AdapterInterface[]): readonly AdapterPair[] {
		const groups = Map.groupBy(
			active.flatMap((adapter) => {
				const trusted = AdapterSum.#isTrusted(adapter)
				return adapter.pairs.map(
					(pair): readonly [pair: AdapterPair, scale: number, trusted: boolean] => [
						pair,
						adapter.scale,
						trusted,
					],
				)
			}),
			([pair]) => pair.name,
		)
		return Object.freeze(
			Array.from(groups.values(), (group) => AdapterSum.#merge(group)).toSorted(
				(left, right) =>
					left.layer - right.layer ||
					ADAPTER_TARGETS.indexOf(left.target) - ADAPTER_TARGETS.indexOf(right.target),
			),
		)
	}

	// Builds one target's pair, whose weights read through to the members.
	static #merge(
		group: ReadonlyArray<readonly [pair: AdapterPair, scale: number, trusted: boolean]>,
	): AdapterPair {
		const [first] = group
		if (first === undefined) {
			throw new InferError('A composed adapter pair needs a member.', { code: 'ARGUMENT' })
		}
		const [pair, scale] = first
		const { name, layer, target, columns, rows } = pair
		const shape = { name, layer, group: pair.group, slot: pair.slot, target, columns, rows }
		if (group.length === 1) {
			const alpha = pair.alpha * scale
			if (!isPositiveNumber(alpha)) {
				throw new InferError(
					`Composed adapter pair ${quoteFaultText(name)} produced a non-positive or non-finite alpha ${renderNumber(alpha)}.`,
					{ code: 'ARGUMENT', context: { name, alpha } },
				)
			}
			return Object.freeze({
				...shape,
				rank: pair.rank,
				alpha,
				get down() {
					return pair.down
				},
				get up() {
					return pair.up
				},
			})
		}
		for (const [member, weight, trusted] of group) {
			const multiplier = AdapterSum.#multiply(member, weight)
			if (!isFiniteNumber(multiplier)) {
				throw new InferError(
					`Composed adapter pair ${quoteFaultText(name)} produced a non-finite multiplier ${renderNumber(multiplier)}.`,
					{ code: 'ARGUMENT', context: { name, multiplier } },
				)
			}
			if (
				(!trusted || Math.abs(multiplier) > 1) &&
				!member.up.every((value) => Number.isFinite(Math.fround(multiplier * value)))
			) {
				throw new InferError(
					`Composed adapter pair ${quoteFaultText(name)} produced a non-finite weight.`,
					{ code: 'ARGUMENT', context: { name } },
				)
			}
		}
		const rank = group.reduce((total, [member]) => total + member.rank, 0)
		return Object.freeze({
			...shape,
			rank,
			alpha: rank,
			get down() {
				return AdapterSum.#down(group, rank)
			},
			get up() {
				return AdapterSum.#up(group, rank)
			},
		})
	}

	// Computes the factor a member's `up` weights take in a sum whose own factor is 1.
	static #multiply(pair: AdapterPair, scale: number): number {
		return scale * (pair.alpha / pair.rank)
	}

	// Stacks the members' `[rank, columns]` weights one after another.
	static #down(
		group: ReadonlyArray<readonly [pair: AdapterPair, scale: number, trusted: boolean]>,
		rank: number,
	): Float32Array {
		const columns = group[0]?.[0].columns ?? 0
		const down = new Float32Array(rank * columns)
		const cursor = { rank: 0 }
		for (const [pair] of group) {
			down.set(pair.down, cursor.rank * columns)
			cursor.rank += pair.rank
		}
		return down
	}

	// Interleaves the members' scaled `[rows, rank]` weights along each row.
	static #up(
		group: ReadonlyArray<readonly [pair: AdapterPair, scale: number, trusted: boolean]>,
		rank: number,
	): Float32Array {
		const rows = group[0]?.[0].rows ?? 0
		const up = new Float32Array(rows * rank)
		const cursor = { rank: 0 }
		for (const [pair, scale] of group) {
			const weights = pair.up
			const multiplier = AdapterSum.#multiply(pair, scale)
			for (let row = 0; row < rows; row += 1) {
				for (let column = 0; column < pair.rank; column += 1) {
					up[row * rank + cursor.rank + column] =
						multiplier * (weights[row * pair.rank + column] ?? 0)
				}
			}
			cursor.rank += pair.rank
		}
		return up
	}
}
