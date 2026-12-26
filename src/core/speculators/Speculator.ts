import type { OptionFieldsFor } from '@orkestrel/contract'
import type { EmitterErrorHandler, EmitterHooks, EmitterInterface } from '@orkestrel/emitter'
import type {
	BackboneInterface,
	DrafterResult,
	GenerationOptions,
	GenerationResult,
	SamplerOptions,
	SequenceEntry,
	SpeculatorEventMap,
	SpeculatorInterface,
	SpeculatorOptions,
	VerifierInterface,
} from '../types.js'
import {
	defaultOption,
	isFiniteNumber,
	isFunction,
	isNumber,
	isObject,
	isRecord,
	optionalOption,
	optionFaultToError,
	pickDefined,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { Emitter } from '@orkestrel/emitter'
import { DRAFT_COUNT, ROUND_ROWS } from '../constants.js'
import { InferError } from '../errors.js'
import {
	checkCount,
	checkDestroyed,
	checkGeneration,
	checkSignal,
	matchesOutOfVocabulary,
	sumDrafterResults,
} from '../helpers.js'

/**
 * Generates tokens by drafting on one backbone and verifying on a local or remote verifier, with the
 * target's exact greedy tokens and, at positive temperature, the target's marginal.
 *
 * @remarks
 * Each round drafts up to `count` proposals after the tokens settled so far, hands the round to the
 * verifier, and yields the proposals the verifier kept followed by the token it drew. A round whose
 * verdict is `'missing'` rejects with the `SOURCE` code, because a verifier that is a `Peer` resends
 * the prefix itself. The `round` event fires once per settled round, before the generator yields
 * that round's tokens. A sampled generation seeds each round's draw from the sampler's seed, the
 * round's prefix length, and the stream that draw uses, so one seed gives one token sequence. A prompt
 * that holds an image embedding, and a generation that shifts its context, are refused with the
 * `UNSUPPORTED` code, because a round carries token ids alone. The speculator owns neither the
 * drafter nor the verifier: `destroy` ends the speculator and its emitter alone.
 *
 * @example
 * ```ts
 * const speculator = new Speculator({ drafter, verifier: target, count: 4 })
 * const tokens = await Array.fromAsync(speculator.generate(prompt, { limit: 8 }))
 * await speculator.destroy()
 * ```
 */
export class Speculator implements SpeculatorInterface {
	readonly #drafter: BackboneInterface
	readonly #draft: NonNullable<BackboneInterface['draft']>
	readonly #verifier: VerifierInterface
	readonly #count: number
	readonly #margin: number | undefined
	readonly #emitter: Emitter<SpeculatorEventMap>
	#destroyed = false

	/**
	 * Creates a speculator over a drafting backbone and a verifier.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code for a `count` that is no positive integer, a `margin` that is
	 * negative or not finite, or a verifier without a `couple` function, and with the `UNSUPPORTED`
	 * code for a drafter whose forward leaves `draft` out.
	 *
	 * @param options - The drafter, the verifier, the most proposals per round, the early-stop margin,
	 * the listeners, and the handler of their errors
	 */
	constructor(options: SpeculatorOptions) {
		const resolved = resolveOptions(
			options,
			{
				drafter: requiredOption(
					(value): value is BackboneInterface =>
						isObject(value) && 'architecture' in value && 'digest' in value,
				),
				verifier: requiredOption(
					(value): value is VerifierInterface => isObject(value) && 'couple' in value,
				),
				count: defaultOption(isNumber, DRAFT_COUNT),
				margin: optionalOption(isNumber),
				on: optionalOption((value): value is EmitterHooks<SpeculatorEventMap> => isRecord(value)),
				error: optionalOption((value): value is EmitterErrorHandler => isFunction(value)),
			} satisfies OptionFieldsFor<SpeculatorOptions>,
			{
				door: 'Speculator',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'Speculator')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkCount(candidate.count, 'A speculator', 'count')
					if (
						candidate.margin !== undefined &&
						(!isFiniteNumber(candidate.margin) || candidate.margin < 0)
					) {
						throw new InferError(
							`A speculator needs a finite margin of 0 or more; it received ${String(candidate.margin)}.`,
							{ code: 'ARGUMENT', context: { margin: String(candidate.margin) } },
						)
					}
					if (!isFunction(candidate.verifier.couple)) {
						throw new InferError('A speculator needs a verifier with a couple function.', {
							code: 'ARGUMENT',
						})
					}
					if (candidate.drafter.draft === undefined) {
						throw new InferError(
							'A speculator drafts on a backbone whose forward implements draft, such as the default KernelForward; this drafter leaves draft out.',
							{ code: 'UNSUPPORTED' },
						)
					}
				},
			},
		)
		const draft = resolved.drafter.draft
		if (draft === undefined) {
			throw new InferError(
				'A speculator drafts on a backbone whose forward implements draft, such as the default KernelForward; this drafter leaves draft out.',
				{ code: 'UNSUPPORTED' },
			)
		}
		this.#drafter = resolved.drafter
		this.#draft = draft
		this.#verifier = resolved.verifier
		this.#count = resolved.count
		this.#margin = resolved.margin
		this.#emitter = new Emitter<SpeculatorEventMap>(
			pickDefined({ on: resolved.on, error: resolved.error }),
		)
	}

	get emitter(): EmitterInterface<SpeculatorEventMap> {
		return this.#emitter
	}

	/**
	 * Generates token ids after a prompt, drafting and verifying each round.
	 *
	 * @remarks
	 * Matches `BackboneInterface.generate`: the generator yields each settled token id and returns why
	 * the generation ended, with the drafter's proposed and kept counts. The sampler's whole `options`
	 * chain reaches the drafter, so each round draws as the sampler would. Rejects with the
	 * `UNSUPPORTED` code for a prompt that holds an image embedding, for options that carry a `shift`,
	 * and for a sampler that exposes no `options` or carries a schema mask; with the `SOURCE` code for
	 * a verdict whose `past` differs from the round's or whose `accepted` exceeds its proposals; with
	 * the `ARGUMENT` code as `checkGeneration` states and for a settled token outside the vocabulary,
	 * before the round emits or yields; with the `ABORT` code when the signal aborts; and with the
	 * `DESTROYED` code after `destroy`. The options' `drafter` and `slot` are not read, and a `prefix`
	 * `checkGeneration` admits, one count or a list, keeps no snapshot.
	 *
	 * @param sequence - The prompt's token ids
	 * @param options - The sampler and the cap on generated tokens
	 * @param signal - Cancels the generation; the pending `next()` then rejects with the `ABORT` code
	 * @returns A generator of each settled token id, returning why the generation ended
	 */
	async *generate(
		sequence: readonly SequenceEntry[],
		options: GenerationOptions = {},
		signal?: AbortSignal,
	): AsyncGenerator<number, GenerationResult> {
		this.#check(signal, 'The speculation')
		if (sequence.some((entry) => typeof entry !== 'number')) {
			throw new InferError(
				'A speculation reads token ids alone; hand an image conversation off through save and load.',
				{ code: 'UNSUPPORTED' },
			)
		}
		if (options.shift !== undefined) {
			throw new InferError('A speculation does not shift its context.', { code: 'UNSUPPORTED' })
		}
		const { architecture, limit } = this.#drafter
		checkGeneration(sequence, options, architecture, limit)
		const history = sequence.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
		const end = Math.min(limit, history.length + (options.limit ?? limit))
		const sampler: SamplerOptions | undefined = options.sampler?.options
		if (options.sampler !== undefined && sampler === undefined) {
			throw new InferError(
				'A speculation needs a sampler that exposes its options, such as Sampler.',
				{ code: 'UNSUPPORTED' },
			)
		}
		if (options.mask !== undefined) {
			throw new InferError('A speculation does not run with a mask.', {
				code: 'UNSUPPORTED',
			})
		}
		const steps: DrafterResult[] = []
		while (history.length < end) {
			this.#check(signal, 'The speculation')
			const count = Math.max(1, Math.min(this.#count, ROUND_ROWS - 1, limit - history.length))
			const round = await this.#draft.call(
				this.#drafter,
				{
					tokens: Uint32Array.from(history),
					count,
					...(sampler === undefined ? {} : { sampler }),
					...(this.#margin === undefined ? {} : { margin: this.#margin }),
				},
				signal,
			)
			const verdict = await this.#verifier.couple(round, signal)
			if (verdict.status !== 'settled') {
				throw new InferError(
					`The verifier holds no prefix of ${round.past} tokens after the round carried them.`,
					{ code: 'SOURCE', context: { past: round.past } },
				)
			}
			if (
				verdict.past !== round.past ||
				!Number.isInteger(verdict.accepted) ||
				verdict.accepted < 0 ||
				verdict.accepted > round.proposals.length
			) {
				throw new InferError(
					`The verifier answered a round of ${round.past} tokens and ${round.proposals.length} proposals with a verdict of ${verdict.past} tokens that keeps ${verdict.accepted}.`,
					{
						code: 'SOURCE',
						context: {
							past: verdict.past,
							expected: round.past,
							accepted: verdict.accepted,
							proposals: round.proposals.length,
						},
					},
				)
			}
			const settled = [
				...round.proposals.slice(0, verdict.accepted).map((item) => item.token),
				verdict.token,
			]
			const stray = settled.find((token) => matchesOutOfVocabulary(token, architecture.vocabulary))
			if (stray !== undefined) {
				throw new InferError(
					`The verifier settled ${stray}, which is no id of the ${architecture.vocabulary}-token vocabulary.`,
					{ code: 'ARGUMENT', context: { token: stray } },
				)
			}
			steps.push({ accepted: verdict.accepted, generated: round.proposals.length })
			this.#emitter.emit('round', verdict)
			for (const token of settled) {
				if (this.#drafter.tokenizer.ends.includes(token)) {
					return { reason: 'end', drafter: sumDrafterResults(steps) }
				}
				history.push(token)
				yield token
				this.#check(signal, 'The speculation')
				if (history.length >= end) {
					return { reason: end === limit ? 'context' : 'limit', drafter: sumDrafterResults(steps) }
				}
			}
		}
		return { reason: end === limit ? 'context' : 'limit', drafter: sumDrafterResults(steps) }
	}

	/** Ends the speculator and its emitter; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		this.#emitter.destroy()
	}

	// Refuses a call on a destroyed speculator, and a call whose signal has aborted.
	#check(signal: AbortSignal | undefined, subject: string): void {
		checkDestroyed(this.#destroyed, 'The speculator')
		checkSignal(signal, subject)
	}
}
