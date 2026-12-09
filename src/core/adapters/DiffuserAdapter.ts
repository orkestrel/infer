import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	DiffuserAdapterInterface,
	DiffuserAdapterOptions,
	DiffuserAdapterPair,
	Digest,
} from '../types.js'
import {
	defaultOption,
	isArray,
	isFiniteNumber,
	isNumber,
	isString,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { InferError } from '../errors.js'
import { checkDiffuserAdapterOptions, renderNumber } from '../helpers.js'

/**
 * Holds an immutable diffusion LoRA adapter whose low-rank projection pairs merge into CLIP and
 * UNet weights at load time.
 *
 * @remarks
 * Construction validates `options` through `checkDiffuserAdapterOptions` and freezes the pair
 * descriptors while retaining their `down` and `up` typed arrays. `scale` defaults to `1` and
 * normalizes `-0` to `0`. Calling `scaled` returns a fresh immutable `DiffuserAdapter` view
 * sharing the underlying `down` and `up` arrays with zero weight copying. `createDiffuserAdapter`
 * reads one from a safetensors LoRA checkpoint.
 *
 * @example
 * ```ts
 * const adapter = new DiffuserAdapter({ digest, pairs })
 * const halved = adapter.scaled(0.5)
 * halved.pairs[0]?.down === adapter.pairs[0]?.down // true
 * ```
 */
export class DiffuserAdapter implements DiffuserAdapterInterface {
	static readonly #trusted = new WeakSet<DiffuserAdapterOptions>()
	readonly #digest: Digest
	readonly #scale: number
	readonly #pairs: readonly DiffuserAdapterPair[]

	/**
	 * Creates an immutable diffusion LoRA adapter from validated options.
	 *
	 * @param options - The digest, low-rank pairs, and optional finite scale multiplier
	 */
	constructor(options: DiffuserAdapterOptions) {
		const trusted = DiffuserAdapter.#trusted.delete(options)
		if (trusted) {
			const scale = options.scale ?? 1
			this.#digest = options.digest
			this.#scale = scale === 0 ? 0 : scale
			this.#pairs = options.pairs
			return
		}
		const resolved = resolveOptions(
			options,
			{
				digest: requiredOption(isString),
				pairs: requiredOption((value): value is readonly DiffuserAdapterPair[] => isArray(value)),
				scale: defaultOption(isNumber, 1),
			} satisfies OptionFieldsFor<DiffuserAdapterOptions>,
			{
				door: 'DiffuserAdapter',
				refuse: (fault) => {
					if (fault.reason !== 'record' && fault.reason !== 'unknown' && fault.reason !== 'read') {
						checkDiffuserAdapterOptions(options)
					}
					const cause = optionFaultToError(fault, 'DiffuserAdapter')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkDiffuserAdapterOptions({
						digest: candidate.digest,
						pairs: candidate.pairs,
						scale: candidate.scale,
					})
				},
			},
		)
		const scale = resolved.scale
		this.#digest = resolved.digest
		this.#scale = scale === 0 ? 0 : scale
		this.#pairs = Object.freeze(resolved.pairs.map((pair) => Object.freeze({ ...pair })))
	}

	get digest(): Digest {
		return this.#digest
	}

	get scale(): number {
		return this.#scale
	}

	get pairs(): readonly DiffuserAdapterPair[] {
		return this.#pairs
	}

	/**
	 * Returns a fresh immutable diffusion adapter view with another finite scale, sharing every
	 * pair's `down` and `up` typed arrays with zero weight copying.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code when `scale` is not a finite number.
	 *
	 * @param scale - The finite scale multiplier
	 * @returns The scaled diffusion adapter view
	 *
	 * @example
	 * ```ts
	 * const halved = adapter.scaled(0.5)
	 * halved.scale // 0.5
	 * ```
	 */
	scaled(scale: number): DiffuserAdapterInterface {
		if (!isFiniteNumber(scale)) {
			throw new InferError(
				`A diffuser adapter needs a finite scale; it received ${renderNumber(scale)}.`,
				{
					code: 'ARGUMENT',
					context: { scale },
				},
			)
		}
		const view: DiffuserAdapterOptions = {
			digest: this.#digest,
			pairs: this.#pairs,
			scale: scale === 0 ? 0 : scale,
		}
		DiffuserAdapter.#trusted.add(view)
		return new DiffuserAdapter(view)
	}
}
