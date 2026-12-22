import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	AdapterInterface,
	AdapterMember,
	AdapterOptions,
	AdapterPair,
	ArchitectureFamily,
	Digest,
} from '../types.js'
import {
	defaultOption,
	isArray,
	isFiniteNumber,
	isFloat32Array,
	isNumber,
	isString,
	keyOf,
	optionalOption,
	optionFaultToError,
	pickDefined,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { ARCHITECTURE_FAMILIES } from '../constants.js'
import { InferError } from '../errors.js'
import { checkAdapterOptions, renderNumber } from '../helpers.js'

/**
 * Holds an immutable LoRA adapter whose low-rank projection pairs modify decoder layers without
 * mutating base weights.
 *
 * @remarks
 * Construction validates `options` through `checkAdapterOptions` and freezes the pair descriptors.
 * A `down` or `up` array whose every value fits `BF16` exactly is held at 2 bytes a value, and each
 * read builds a fresh `Float32Array` of the same bits; any other array is retained as given. `scale`
 * defaults to `1` and normalizes `-0` to `0`. Calling `scaled` returns a fresh immutable `Adapter`
 * view sharing the pairs with zero weight copying. `createAdapter` reads one from a GGUF adapter
 * file.
 *
 * @example
 * ```ts
 * const adapter = new Adapter({ digest, family: 'llama', alpha: 4, pairs })
 * const halved = adapter.scaled(0.5)
 * halved.pairs === adapter.pairs // true
 * ```
 */
export class Adapter implements AdapterInterface {
	static readonly #trusted = new WeakSet<AdapterOptions>()
	readonly #digest: Digest
	readonly #family: ArchitectureFamily
	readonly #alpha: number
	readonly #base: Digest | undefined
	readonly #scale: number
	readonly #pairs: readonly AdapterPair[]
	readonly #members: readonly AdapterMember[] | undefined

	/**
	 * Creates an immutable LoRA adapter from validated options.
	 *
	 * @param options - The digest, target family, alpha, optional base digest, optional scale,
	 * optional composed members, and low-rank pairs
	 */
	constructor(options: AdapterOptions) {
		const trusted = Adapter.#trusted.delete(options)
		if (trusted) {
			const scale = options.scale ?? 1
			this.#digest = options.digest
			this.#family = options.family
			this.#alpha = options.alpha
			this.#base = options.base
			this.#scale = scale === 0 ? 0 : scale
			this.#pairs = options.pairs
			this.#members = options.members
			return
		}
		const resolved = resolveOptions(
			options,
			{
				digest: requiredOption(isString),
				family: requiredOption(keyOf(ARCHITECTURE_FAMILIES)),
				alpha: requiredOption(isNumber),
				pairs: requiredOption((value): value is readonly AdapterPair[] => isArray(value)),
				base: optionalOption(isString),
				scale: defaultOption(isNumber, 1),
				members: optionalOption((value): value is readonly AdapterMember[] => isArray(value)),
			} satisfies OptionFieldsFor<AdapterOptions>,
			{
				door: 'Adapter',
				refuse: (fault) => {
					if (fault.reason !== 'record' && fault.reason !== 'unknown' && fault.reason !== 'read') {
						checkAdapterOptions(options)
					}
					const cause = optionFaultToError(fault, 'Adapter')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkAdapterOptions({
						digest: candidate.digest,
						family: candidate.family,
						alpha: candidate.alpha,
						pairs: candidate.pairs,
						scale: candidate.scale,
						...pickDefined({ base: candidate.base, members: candidate.members }),
					})
				},
			},
		)
		const scale = resolved.scale
		this.#digest = resolved.digest
		this.#family = resolved.family
		this.#alpha = resolved.alpha
		this.#base = resolved.base
		this.#scale = scale === 0 ? 0 : scale
		this.#pairs = Object.freeze(resolved.pairs.map((pair) => Adapter.#hold(pair)))
		this.#members =
			resolved.members === undefined
				? undefined
				: Object.freeze(resolved.members.map((member) => Object.freeze({ ...member })))
	}

	get digest(): Digest {
		return this.#digest
	}

	get family(): ArchitectureFamily {
		return this.#family
	}

	get alpha(): number {
		return this.#alpha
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

	get members(): readonly AdapterMember[] | undefined {
		return this.#members
	}

	/**
	 * Returns a fresh immutable adapter view with another finite scale, sharing every pair with zero
	 * weight copying.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code when `scale` is not a finite number.
	 *
	 * @param scale - The finite scale multiplier
	 * @returns The scaled adapter view
	 *
	 * @example
	 * ```ts
	 * const halved = adapter.scaled(0.5)
	 * halved.scale // 0.5
	 * ```
	 */
	scaled(scale: number): AdapterInterface {
		if (!isFiniteNumber(scale)) {
			throw new InferError(`An adapter needs a finite scale; it received ${renderNumber(scale)}.`, {
				code: 'ARGUMENT',
				context: { scale },
			})
		}
		const view: AdapterOptions = {
			digest: this.#digest,
			family: this.#family,
			alpha: this.#alpha,
			pairs: this.#pairs,
			scale: scale === 0 ? 0 : scale,
			...pickDefined({ base: this.#base, members: this.#members }),
		}
		Adapter.#trusted.add(view)
		return new Adapter(view)
	}

	// Freezes a pair over its packed weights, widening them on each read.
	static #hold(pair: AdapterPair): AdapterPair {
		const { down, up, ...rest } = pair
		const first = Adapter.#pack(down)
		const second = Adapter.#pack(up)
		return Object.freeze({
			...rest,
			get down() {
				return Adapter.#widen(first)
			},
			get up() {
				return Adapter.#widen(second)
			},
		})
	}

	// Keeps the high half of every value where each low half is zero, and the array itself otherwise.
	static #pack(values: Float32Array): Uint16Array | Float32Array {
		const bits = new Uint32Array(values.buffer, values.byteOffset, values.length)
		if (bits.some((word) => (word & 0xffff) !== 0)) return values
		const words = new Uint16Array(bits.length)
		for (let index = 0; index < bits.length; index += 1) words[index] = (bits[index] ?? 0) >>> 16
		return words
	}

	// Rebuilds the single-precision values of packed weights.
	static #widen(words: Uint16Array | Float32Array): Float32Array {
		if (isFloat32Array(words)) return words
		const bits = new Uint32Array(words.length)
		for (let index = 0; index < words.length; index += 1) bits[index] = (words[index] ?? 0) << 16
		return new Float32Array(bits.buffer)
	}
}
