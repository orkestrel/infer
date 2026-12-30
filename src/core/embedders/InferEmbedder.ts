import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	EmbedderInterface,
	EmbedderModel,
	EmbedOptions,
	VectorPurpose,
} from '@orkestrel/vector'
import type { BackboneInterface, InferEmbedderOptions } from '../types.js'
import {
	isArray,
	isNumber,
	isObject,
	isString,
	optionFaultToError,
	optionalOption,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { isTimeoutSignal } from '@orkestrel/timeout'
import { VectorError } from '@orkestrel/vector'
import { INFER_EMBED_NAME } from '../constants.js'
import { isInferError } from '../errors.js'
import { matchesTokenBound, renderInferEmbedRevision } from '../helpers.js'

/**
 * Produces unnormalized float32 embeddings from a frozen backbone or `BackbonePool`.
 *
 * @remarks
 * Implements `EmbedderInterface<string>` in-process over `backbone.embed(tokens, depth, signal)`.
 * Construction validates `backbone`, integer `depth` in `1..backbone.architecture.layers`, and
 * non-empty `id`, throwing `VectorError` coded `ARGUMENT` on any option fault.
 *
 * `model.revision` is the synchronous canonical string returned by `renderInferEmbedRevision`,
 * encoding `base` digest, `depth`, `strict`, active non-zero-scale `adapter` digest and scale,
 * and active `patch` digest. Each `embed` call checks `renderInferEmbedRevision` both before and
 * after every `await backbone.embed(...)` call and throws `VectorError` coded `MISMATCH` on drift.
 *
 * Residual boundaries:
 * - **`BackbonePool` construction snapshots:** `BackbonePool` exposes frozen construction-time
 *   `adapter`, `patch`, `strict`, and `digest` snapshots. FIFO per-call leasing works
 *   automatically, but runtime drift detection applies only to direct `Backbone` instances.
 * - **Switch-and-restore race:** `Backbone.#epoch` is private, so a switch-and-restore queued
 *   behind an in-flight `embed` can return the revision string to its original value before the
 *   post-`await` check runs.
 * - **`purpose` option:** `EmbedOptions.purpose` is validated when supplied and ignored because
 *   `Backbone.embed` accepts no purpose argument.
 * - **Normalization:** Vectors are copied into fresh `Float32Array` instances with post-narrowing
 *   finiteness verification and `-0` canonicalized to `+0`, without L2 normalization.
 *
 * @example
 * ```ts
 * const embedder = new InferEmbedder({ backbone })
 * const [vector] = await embedder.embed(['Refund my order'])
 * vector?.length === backbone.architecture.dimension // true
 * ```
 */
export class InferEmbedder implements EmbedderInterface<string> {
	readonly #backbone: BackboneInterface
	readonly #depth: number
	readonly #model: EmbedderModel

	/**
	 * Creates an embedder over a loaded backbone or `BackbonePool`.
	 *
	 * @param options - The backbone, optional block depth, and optional logical model id
	 */
	constructor(options: InferEmbedderOptions) {
		const resolved = resolveOptions(
			options,
			{
				backbone: requiredOption(
					(value): value is BackboneInterface =>
						isObject(value) &&
						'architecture' in value &&
						'digest' in value &&
						'tokenizer' in value &&
						'strict' in value &&
						'limit' in value &&
						'embed' in value &&
						typeof value.embed === 'function',
				),
				depth: optionalOption(isNumber),
				id: optionalOption(isString),
			} satisfies OptionFieldsFor<InferEmbedderOptions>,
			{
				door: 'InferEmbedder',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'InferEmbedder')
					return new VectorError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					const { backbone } = candidate
					if (!isString(backbone.digest) || backbone.digest.length === 0) {
						throw new VectorError('An infer embedder needs a backbone with a non-empty digest.', {
							code: 'ARGUMENT',
							context: { field: 'backbone' },
						})
					}
					const { architecture } = backbone
					if (
						!isObject(architecture) ||
						!Number.isInteger(architecture.layers) ||
						architecture.layers < 1 ||
						!Number.isInteger(architecture.dimension) ||
						architecture.dimension < 1
					) {
						throw new VectorError(
							'An infer embedder needs positive integer backbone layers and dimension.',
							{ code: 'ARGUMENT', context: { field: 'backbone' } },
						)
					}
					if (!Number.isInteger(backbone.limit) || backbone.limit < 1) {
						throw new VectorError('An infer embedder needs a positive integer backbone limit.', {
							code: 'ARGUMENT',
							context: { field: 'backbone' },
						})
					}
					if (typeof backbone.strict !== 'boolean') {
						throw new VectorError('An infer embedder needs a boolean backbone strict flag.', {
							code: 'ARGUMENT',
							context: { field: 'backbone' },
						})
					}
					if (!isObject(backbone.tokenizer) || typeof backbone.tokenizer.encode !== 'function') {
						throw new VectorError('An infer embedder needs a backbone tokenizer with encode().', {
							code: 'ARGUMENT',
							context: { field: 'backbone' },
						})
					}
					const depth = candidate.depth ?? architecture.layers
					if (!Number.isInteger(depth) || depth < 1 || depth > architecture.layers) {
						throw new VectorError(
							`An infer embedder depth must be an integer from 1 to ${String(architecture.layers)}.`,
							{
								code: 'ARGUMENT',
								context: { field: 'depth', depth, layers: architecture.layers },
							},
						)
					}
					if (candidate.id !== undefined && candidate.id.trim().length === 0) {
						throw new VectorError('An infer embedder id must be a non-empty string.', {
							code: 'ARGUMENT',
							context: { field: 'id' },
						})
					}
				},
			},
		)
		const { backbone } = resolved
		const depth = resolved.depth ?? backbone.architecture.layers
		const id = resolved.id ?? backbone.digest
		this.#backbone = backbone
		this.#depth = depth
		this.#model = Object.freeze({
			provider: INFER_EMBED_NAME,
			id,
			revision: renderInferEmbedRevision(backbone, depth),
			dimension: backbone.architecture.dimension,
			precision: 'float32',
		})
	}

	get model(): EmbedderModel {
		return this.#model
	}

	/**
	 * Embeds ordered strings into fresh unnormalized `Float32Array` vectors.
	 *
	 * @param inputs - Ordered input texts to encode and embed
	 * @param options - Optional abort signal and validated (ignored) purpose hint
	 * @returns One fresh `Float32Array` per input in input order
	 */
	async embed(inputs: readonly string[], options?: EmbedOptions): Promise<readonly Float32Array[]> {
		if (!isArray(inputs) || !inputs.every(isString)) {
			throw new VectorError('Embed inputs must be an array of strings.', {
				code: 'ARGUMENT',
				context: { field: 'inputs' },
			})
		}
		const resolved =
			options === undefined
				? undefined
				: resolveOptions(
						options,
						{
							signal: optionalOption(isTimeoutSignal),
							purpose: optionalOption(
								(value): value is VectorPurpose => value === 'document' || value === 'query',
							),
						} satisfies OptionFieldsFor<EmbedOptions>,
						{
							door: 'InferEmbedder.embed',
							refuse: (fault) => {
								const cause = optionFaultToError(fault, 'InferEmbedder.embed')
								return new VectorError(cause.message, {
									code: 'ARGUMENT',
									...(fault.key === undefined ? {} : { context: { field: fault.key } }),
									cause,
								})
							},
						},
					)
		const signal = resolved?.signal
		if (signal?.aborted) {
			throw new VectorError('The embed call was aborted.', {
				code: 'ABORT',
				cause: signal.reason,
			})
		}
		this.#checkRevision()
		if (inputs.length === 0) return []
		const batches: Array<readonly number[]> = []
		for (let index = 0; index < inputs.length; index += 1) {
			batches.push(this.#encode(inputs[index] ?? '', index))
		}
		const results: Float32Array[] = []
		for (const tokens of batches) {
			if (signal?.aborted) {
				throw new VectorError('The embed call was aborted.', {
					code: 'ABORT',
					cause: signal.reason,
				})
			}
			const feature = await this.#embed(tokens, signal)
			this.#checkRevision()
			results.push(this.#copy(feature))
		}
		return results
	}

	#checkRevision(): void {
		const current = renderInferEmbedRevision(this.#backbone, this.#depth)
		if (current !== this.#model.revision) {
			throw new VectorError(
				'The backbone hidden-state binding drifted from the embedder revision.',
				{
					code: 'MISMATCH',
					context: { expected: this.#model.revision, received: current },
				},
			)
		}
	}

	#encode(text: string, index: number): readonly number[] {
		const { limit, tokenizer } = this.#backbone
		if (!matchesTokenBound(tokenizer, text, limit)) {
			throw new VectorError(
				`Embed input ${String(index)} holds more than ${String(limit * tokenizer.span)} UTF-8 bytes.`,
				{ code: 'ARGUMENT', context: { index, limit, span: tokenizer.span } },
			)
		}
		const tokens = this.#tokenize(text, index)
		if (tokens.length < 1 || tokens.length > limit) {
			throw new VectorError(
				`Embed input ${String(index)} encodes to ${String(tokens.length)} tokens; expected 1 to ${String(limit)}.`,
				{ code: 'ARGUMENT', context: { index, tokens: tokens.length, limit } },
			)
		}
		return tokens
	}

	#tokenize(text: string, index: number): readonly number[] {
		try {
			return this.#backbone.tokenizer.encode(text)
		} catch (error) {
			throw new VectorError(`The tokenizer could not encode embed input ${String(index)}.`, {
				code: 'ARGUMENT',
				context: { index },
				cause: error,
			})
		}
	}

	async #embed(tokens: readonly number[], signal: AbortSignal | undefined): Promise<Float32Array> {
		try {
			return await this.#backbone.embed(tokens, this.#depth, signal)
		} catch (error) {
			if (signal?.aborted) {
				throw new VectorError('The embed call was aborted.', {
					code: 'ABORT',
					cause: error,
				})
			}
			if (isInferError(error) && error.code === 'DESTROYED') {
				throw new VectorError(error.message, { code: 'DESTROYED', cause: error })
			}
			if (isInferError(error) && error.code === 'ABORT') {
				throw new VectorError(error.message, { code: 'ABORT', cause: error })
			}
			throw new VectorError(error instanceof Error ? error.message : 'Backbone embedding failed.', {
				code: 'EMBED',
				cause: error,
			})
		}
	}

	#copy(feature: Float32Array): Float32Array {
		const { dimension } = this.#model
		if (feature.length !== dimension) {
			throw new VectorError(
				`Backbone returned ${String(feature.length)} coordinates; expected ${String(dimension)}.`,
				{ code: 'EMBED', context: { expected: dimension, received: feature.length } },
			)
		}
		const output = new Float32Array(dimension)
		for (let index = 0; index < dimension; index += 1) {
			output[index] = feature[index] ?? Number.NaN
			const narrowed = output[index] ?? Number.NaN
			if (!Number.isFinite(narrowed)) {
				throw new VectorError(
					`Backbone returned a non-finite coordinate at index ${String(index)}.`,
					{ code: 'EMBED', context: { index } },
				)
			}
			if (Object.is(narrowed, -0)) output[index] = 0
		}
		return output
	}
}
