import type { RandomFunction } from '@orkestrel/contract'
import type {
	MaskState,
	SamplerInterface,
	SamplerOptions,
	SchemaMaskInterface,
	SelectResult,
} from '../types.js'
import { seededRandom } from '@orkestrel/contract'
import { PASS_SELECT_LIMIT } from '../constants.js'
import { LearnError } from '../errors.js'
import {
	checkSamplerOptions,
	computeDraw,
	computeSoftmax,
	computeTopK,
	computeTopP,
	penalizePresence,
} from '../helpers.js'

/**
 * Draws the next token id from next-token logits through llama.cpp's chain of the presence penalty,
 * top-k, top-p, temperature, and draw, repeatably under its seed.
 *
 * @remarks
 * The presence penalty opens the chain at every temperature, as llama.cpp's penalty sampler does:
 * `penalizePresence` takes `presence` off the logit of each token among the last `PRESENCE_WINDOW`
 * ids the sample reads, on a copy. At a temperature of 0 the sampler then returns the id
 * `computeTopK` puts first, the highest logit and the lowest id among equal logits, and takes no
 * draw. Above 0, it orders the tokens with `computeTopK`, keeps `topK` of them, cuts that run with
 * `computeTopP` over the unscaled logits, weighs the rest with `computeSoftmax` at its temperature,
 * and takes one draw of `seededRandom` of `@orkestrel/contract` for `computeDraw`. Every step uses
 * the arithmetic `exponentiate` and sums in the tokens' order, so one seed gives one sequence on
 * every host. A logit of `Infinity` takes every draw, shared evenly with the other kept `Infinity`
 * logits, and a logit of `-Infinity` is never drawn while a kept logit is higher. Construction
 * refuses options `checkSamplerOptions` refuses, with the `ARGUMENT` code. Without a seed, it draws
 * one from `crypto.getRandomValues`.
 *
 * @example
 * ```ts
 * const sampler = new Sampler({ temperature: 0.8, topK: 40, topP: 0.9, presence: 1.5, seed: 7 })
 * sampler.sample(new Float32Array([0.5, 2, 1]), [1]) // one id below 3
 * ```
 */
export class Sampler implements SamplerInterface {
	readonly #temperature: number
	readonly #topK: number | undefined
	readonly #topP: number
	readonly #presence: number
	readonly #seed: number
	readonly #random: RandomFunction
	readonly #mask: SchemaMaskInterface | undefined
	#state: MaskState | undefined

	/**
	 * Creates a sampler from its options.
	 *
	 * @param options - The temperature, the top-k and top-p cuts, the presence penalty, the seed, and
	 * an optional schema mask
	 */
	constructor(options: SamplerOptions = {}) {
		checkSamplerOptions(options)
		this.#temperature = options.temperature ?? 0
		this.#topK = options.topK
		this.#topP = options.topP ?? 1
		this.#presence = options.presence ?? 0
		this.#seed =
			options.seed ?? new DataView(crypto.getRandomValues(new Uint8Array(4)).buffer).getUint32(0)
		this.#random = seededRandom(this.#seed)
		this.#mask = options.mask
		this.#state = options.mask?.reset()
	}

	get seed(): number {
		return this.#seed
	}

	/**
	 * Holds the bounded top-k candidate count (`1` for greedy or `topK <= PASS_SELECT_LIMIT`) when
	 * device-side selection can run without full-vocabulary readback, or `undefined` when presence
	 * penalty, schema masking, or wide/unbounded top-k sampling requires full logits.
	 */
	get limit(): number | undefined {
		if (this.#presence !== 0 || this.#mask !== undefined) return undefined
		if (this.#temperature === 0) return 1
		if (this.#topK !== undefined && this.#topK <= PASS_SELECT_LIMIT) return this.#topK
		return undefined
	}

	/**
	 * Draws one token id from pre-selected top-k candidates ordered by descending logit and ascending
	 * token id on ties, matching `sample(fullLogits)` identically when `limit` is defined.
	 *
	 * @param candidates - The top-k token ids and logits returned by device-side selection
	 * @returns The drawn token id
	 */
	select(candidates: SelectResult): number {
		const { ids, logits } = candidates
		if (ids.length === 0 || ids.length !== logits.length) {
			throw new LearnError('A sampler selects from at least one candidate pair.', {
				code: 'ARGUMENT',
				context: { ids: ids.length, logits: logits.length },
			})
		}
		const fault = logits.findIndex(Number.isNaN)
		if (fault !== -1) {
			throw new LearnError(
				`A sampler reads candidate logits without NaN; candidate ${fault} is NaN.`,
				{ code: 'ARGUMENT', context: { index: fault } },
			)
		}
		if (this.#temperature === 0) return ids[0] ?? 0
		const order = Uint32Array.from({ length: ids.length }, (_, index) => index)
		const kept = order.subarray(0, computeTopP(logits, order, this.#topP))
		const picked =
			kept[computeDraw(computeSoftmax(logits, kept, this.#temperature), this.#random())] ?? 0
		return ids[picked] ?? 0
	}

	/**
	 * Draws one token id from next-token logits.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code when the logits are empty or hold a NaN. The logits are read and
	 * never changed.
	 *
	 * @param logits - The score of each token in the vocabulary, by id
	 * @param tokens - The token ids the logits follow, whose last `PRESENCE_WINDOW` the presence
	 * penalty reads. Default: none, so no token is penalized
	 * @returns The drawn token id
	 */
	sample(logits: Float32Array, tokens: readonly number[] = []): number {
		if (logits.length === 0) {
			throw new LearnError('A sampler draws from at least one logit; it received none.', {
				code: 'ARGUMENT',
				context: { length: 0 },
			})
		}
		const fault = logits.findIndex(Number.isNaN)
		if (fault !== -1) {
			throw new LearnError(`A sampler reads logits without NaN; the logit of id ${fault} is NaN.`, {
				code: 'ARGUMENT',
				context: { id: fault },
			})
		}
		const penalized = penalizePresence(logits, tokens, this.#presence)
		const mask = this.#mask
		const state = this.#state
		const scores =
			mask !== undefined && state !== undefined
				? penalized === logits
					? new Float32Array(logits)
					: penalized
				: penalized
		if (mask !== undefined && state !== undefined) {
			mask.mask(state, scores)
		}
		const order =
			this.#temperature === 0 ? undefined : computeTopK(scores, this.#topK ?? scores.length)
		const kept =
			order === undefined ? undefined : order.subarray(0, computeTopP(scores, order, this.#topP))
		const token =
			kept === undefined
				? (computeTopK(scores, 1)[0] ?? 0)
				: (kept[computeDraw(computeSoftmax(scores, kept, this.#temperature), this.#random())] ?? 0)
		if (mask !== undefined && state !== undefined) {
			this.#state = mask.advance(state, token)
		}
		return token
	}
}
