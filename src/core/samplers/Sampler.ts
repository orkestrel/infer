import type { OptionFieldsFor, RandomFunction } from '@orkestrel/contract'
import type {
	DraftProposal,
	SamplerInterface,
	SamplerOptions,
	SelectResult,
	TokenDistribution,
} from '../types.js'
import {
	defaultOption,
	isNumber,
	lazyOption,
	optionalOption,
	optionFaultToError,
	pickDefined,
	resolveOptions,
	seededRandom,
} from '@orkestrel/contract'
import { PASS_SELECT_LIMIT, PRESENCE_WINDOW } from '../constants.js'
import { InferError } from '../errors.js'
import {
	biasLogits,
	checkSamplerOptions,
	computeDraw,
	computeMinP,
	computeSoftmax,
	computeTopK,
	computeTopP,
	coupleProposal,
	penalizeLogits,
} from '../helpers.js'
import { isLogitBias } from '../validators.js'

/**
 * Draws the next token id from next-token logits through llama.cpp's chain of recent-token
 * penalties, token bias, top-k, top-p, min-p, temperature, and draw,
 * repeatably under its seed.
 *
 * @remarks
 * Recent-token penalties (`repeat`, `frequency`, `presence` over the last `window` tokens) and
 * additive `bias` open the chain at every temperature. At a
 * temperature of 0 the sampler returns the id `computeTopK` puts first, the highest logit and the
 * lowest id among equal logits, and takes no draw. Above 0, it orders the tokens with
 * `computeTopK`, keeps `topK` of them, cuts that run with `computeTopP` and `computeMinP` over the
 * unscaled logits, weighs the rest with `computeSoftmax` at its temperature, and takes one draw of
 * `seededRandom` of `@orkestrel/contract` for `computeDraw`. Every step uses the arithmetic
 * `exponentiate` and sums in the tokens' order, so one seed gives one sequence on every host.
 * Construction refuses options `checkSamplerOptions` refuses, with the `ARGUMENT` code. Without a
 * seed, it draws one from `crypto.getRandomValues`.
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
	readonly #minP: number
	readonly #presence: number
	readonly #frequency: number
	readonly #repeat: number
	readonly #window: number
	readonly #bias: Readonly<Record<number, number>> | undefined
	readonly #seed: number
	readonly #random: RandomFunction
	readonly #options: SamplerOptions

	/**
	 * Creates a sampler from its options.
	 *
	 * @param options - The temperature, top-k, top-p, min-p, recent-token penalties, logit bias,
	 * and seed
	 */
	constructor(options: SamplerOptions = {}) {
		const resolved = resolveOptions(
			options,
			{
				temperature: defaultOption(isNumber, 0),
				topK: optionalOption(isNumber),
				topP: defaultOption(isNumber, 1),
				minP: defaultOption(isNumber, 0),
				presence: defaultOption(isNumber, 0),
				frequency: defaultOption(isNumber, 0),
				repeat: defaultOption(isNumber, 1),
				window: defaultOption(isNumber, PRESENCE_WINDOW),
				bias: optionalOption(isLogitBias),
				seed: lazyOption(isNumber, () =>
					new DataView(crypto.getRandomValues(new Uint8Array(4)).buffer).getUint32(0),
				),
			} satisfies OptionFieldsFor<SamplerOptions>,
			{
				door: 'Sampler',
				refuse: (fault) => {
					if (fault.reason !== 'record' && fault.reason !== 'unknown' && fault.reason !== 'read') {
						checkSamplerOptions(options)
					}
					const cause = optionFaultToError(fault, 'Sampler')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkSamplerOptions(pickDefined(candidate))
				},
			},
		)
		this.#temperature = resolved.temperature
		this.#topK = resolved.topK
		this.#topP = resolved.topP
		this.#minP = resolved.minP
		this.#presence = resolved.presence
		this.#frequency = resolved.frequency
		this.#repeat = resolved.repeat
		this.#window = resolved.window
		this.#bias =
			resolved.bias !== undefined && Object.keys(resolved.bias).length > 0
				? Object.freeze({ ...resolved.bias })
				: undefined
		this.#seed = resolved.seed
		this.#random = seededRandom(this.#seed)
		this.#options = Object.freeze({
			seed: this.#seed,
			temperature: this.#temperature,
			topP: this.#topP,
			minP: this.#minP,
			presence: this.#presence,
			frequency: this.#frequency,
			repeat: this.#repeat,
			window: this.#window,
			...pickDefined({
				topK: this.#topK,
				bias: this.#bias,
			}),
		})
	}

	get seed(): number {
		return this.#seed
	}

	/**
	 * Holds the normalized options the sampler draws with, frozen, every default filled in and each
	 * absent optional key left out, so a speculation forwards the whole chain to its drafter.
	 */
	get options(): SamplerOptions {
		return this.#options
	}

	/** Holds the configured sampling temperature, `0` for greedy sampling. */
	get temperature(): number {
		return this.#temperature
	}

	/**
	 * Holds the bounded top-k candidate count (`1` for greedy or `topK <= PASS_SELECT_LIMIT`) when
	 * device-side selection can run without full-vocabulary readback, or `undefined` when min-p
	 * filtering or wide/unbounded top-k sampling requires full logits.
	 *
	 * @remarks
	 * Recent-token penalties and logit bias leave the count in place: a selection carries them as
	 * `SelectCommand.penalty` and `SelectCommand.bias`, which `resolveSelectAdjustment` builds from
	 * `options`, and applies them before its top-k cut.
	 */
	get limit(): number | undefined {
		if (this.#minP > 0) return undefined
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
			throw new InferError('A sampler selects from at least one candidate pair.', {
				code: 'ARGUMENT',
				context: { ids: ids.length, logits: logits.length },
			})
		}
		const fault = logits.findIndex(Number.isNaN)
		if (fault !== -1) {
			throw new InferError(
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
	 * Computes the candidate token distribution induced by penalties, bias, top-k, top-p, min-p,
	 * and temperature without advancing the RNG stream.
	 *
	 * @param logits - The score of each token in the vocabulary, by id
	 * @param tokens - The token ids the logits follow, whose last `window` penalties read
	 * @returns The normalized candidate `TokenDistribution`
	 */
	distribute(logits: Float32Array, tokens: readonly number[] = []): TokenDistribution {
		if (this.#canGreedyFast(tokens)) {
			return {
				ids: Uint32Array.of(this.#greedyArgmax(logits)),
				probabilities: Float64Array.of(1),
			}
		}
		const scores = this.#scores(logits, tokens)
		if (this.#temperature === 0) {
			return {
				ids: Uint32Array.of(computeTopK(scores, 1)[0] ?? 0),
				probabilities: Float64Array.of(1),
			}
		}
		const order = computeTopK(scores, this.#topK ?? scores.length)
		const topped = order.subarray(0, computeTopP(scores, order, this.#topP))
		const kept =
			this.#minP > 0 ? topped.subarray(0, computeMinP(scores, topped, this.#minP)) : topped
		const probabilities = computeSoftmax(scores, kept, this.#temperature)
		return {
			ids: Uint32Array.from(kept),
			probabilities,
		}
	}

	/**
	 * Draws one token id from a precomputed `TokenDistribution` using this sampler's RNG stream.
	 *
	 * @param distribution - Normalized candidate token distribution
	 * @returns The drawn token id
	 */
	draw(distribution: TokenDistribution): number {
		if (
			distribution.ids.length === 0 ||
			distribution.ids.length !== distribution.probabilities.length
		) {
			throw new InferError(
				'A sampler draws from a non-empty TokenDistribution with equal id and probability lengths.',
				{
					code: 'ARGUMENT',
					context: {
						ids: distribution.ids.length,
						probabilities: distribution.probabilities.length,
					},
				},
			)
		}
		if (this.#temperature === 0) return distribution.ids[0] ?? 0
		const index = computeDraw(distribution.probabilities, this.#random())
		return distribution.ids[index === -1 ? distribution.ids.length - 1 : index] ?? 0
	}

	/**
	 * Executes one Doeblin–Thorisson maximal-coupling step between a target distribution and a draft
	 * proposal.
	 *
	 * @param target - Normalized target `TokenDistribution` `p`
	 * @param proposal - Drafted token paired with its normalized `TokenDistribution` `q`
	 * @returns The sampled token matching `target` marginally, and whether `proposal.token` was accepted
	 */
	couple(
		target: TokenDistribution,
		proposal: DraftProposal,
	): readonly [token: number, accepted: boolean] {
		return coupleProposal(target, proposal, this.#random)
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
		if (this.#canGreedyFast(tokens)) {
			return this.#greedyArgmax(logits)
		}
		return this.draw(this.distribute(logits, tokens))
	}

	#canGreedyFast(tokens: readonly number[]): boolean {
		if (this.#temperature !== 0 || this.#bias !== undefined) return false
		return (
			this.#window === 0 ||
			tokens.length === 0 ||
			(this.#presence === 0 && this.#frequency === 0 && this.#repeat === 1)
		)
	}

	#greedyArgmax(logits: Float32Array): number {
		if (logits.length === 0) {
			throw new InferError('A sampler draws from at least one logit; it received none.', {
				code: 'ARGUMENT',
				context: { length: 0 },
			})
		}
		const first = logits[0] ?? Number.NaN
		if (Number.isNaN(first)) {
			throw new InferError('A sampler reads logits without NaN; the logit of id 0 is NaN.', {
				code: 'ARGUMENT',
				context: { id: 0 },
			})
		}
		let bestId = 0
		let bestVal = first
		for (let index = 1; index < logits.length; index += 1) {
			const value = logits[index] ?? 0
			if (!(value <= bestVal)) {
				if (Number.isNaN(value)) {
					throw new InferError(
						`A sampler reads logits without NaN; the logit of id ${index} is NaN.`,
						{
							code: 'ARGUMENT',
							context: { id: index },
						},
					)
				}
				bestVal = value
				bestId = index
			}
		}
		return bestId
	}

	#scores(logits: Float32Array, tokens: readonly number[]): Float32Array {
		if (logits.length === 0) {
			throw new InferError('A sampler draws from at least one logit; it received none.', {
				code: 'ARGUMENT',
				context: { length: 0 },
			})
		}
		for (let index = 0; index < logits.length; index += 1) {
			if (Number.isNaN(logits[index])) {
				throw new InferError(
					`A sampler reads logits without NaN; the logit of id ${index} is NaN.`,
					{
						code: 'ARGUMENT',
						context: { id: index },
					},
				)
			}
		}
		const penalized = penalizeLogits(logits, tokens, {
			presence: this.#presence,
			frequency: this.#frequency,
			repeat: this.#repeat,
			window: this.#window,
		})
		const biased = this.#bias === undefined ? penalized : biasLogits(penalized, this.#bias)
		return biased
	}
}
