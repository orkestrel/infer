import type { OptionFieldsFor } from '@orkestrel/contract'
import type { Digest, HeadInterface, HeadOptions, HeadRecord, HeadWeights } from '../types.js'
import {
	isBoolean,
	isString,
	optionFaultToError,
	requiredOption,
	resolveOptionFields,
} from '@orkestrel/contract'
import { SHA256_PATTERN } from '../constants.js'
import { InferError } from '../errors.js'
import { admitHeadRecord, checkHeadWeights, computeMasses } from '../helpers.js'

/**
 * Turns a backbone feature into a calibrated distribution over a head's labels.
 *
 * @remarks
 * The head standardizes each feature element as `(feature[c] - mean[c]) / scale[c]`, computes each
 * label's logit as its bias plus the dot product of its weight row with the standardized feature,
 * divides the logit by the record's calibration temperature and adds the label's calibration bias,
 * then takes the softmax, all in double precision. If `strict` is `true`, the softmax
 * exponentiates through `exponentiate`; if `false`, through `Math.exp`. The head owns copies of the
 * record and the weights. Construction refuses a digest that is not 64 lowercase hexadecimal
 * characters with the `ARGUMENT` code, a record that fails `admitHeadRecord` with the `RECORD` code,
 * and weights that fail `checkHeadWeights` with the `ARGUMENT` code. `createHead` reads one from a
 * head file and binds it to a backbone.
 *
 * @example
 * ```ts
 * const head = new Head({ digest, record, weights, strict: false })
 * head.predict(feature) // one probability per label, summing to 1
 * ```
 */
export class Head implements HeadInterface {
	readonly #digest: Digest
	readonly #record: HeadRecord
	readonly #weights: HeadWeights
	readonly #strict: boolean

	/**
	 * Creates a head from its file's digest, its record, its weights, and its softmax mode.
	 *
	 * @param options - The digest of the head file, its record, its weights, and its softmax mode
	 */
	constructor(options: HeadOptions) {
		const { digest, record, weights, strict } = resolveOptionFields(
			options,
			{
				digest: requiredOption(isString),
				record: requiredOption((value): value is HeadRecord => value !== undefined),
				weights: requiredOption((value): value is HeadWeights => value !== undefined),
				strict: requiredOption(isBoolean),
			} satisfies OptionFieldsFor<HeadOptions>,
			{
				door: 'Head',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'Head')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
			},
		)
		if (!SHA256_PATTERN.test(digest)) {
			throw new InferError('A head digest is 64 lowercase hexadecimal characters.', {
				code: 'ARGUMENT',
			})
		}
		const admitted = admitHeadRecord(record)
		checkHeadWeights(weights, admitted.labels.length)
		this.#digest = digest
		this.#record = admitted
		this.#weights = {
			matrix: weights.matrix.slice(),
			bias: weights.bias.slice(),
			mean: weights.mean.slice(),
			scale: weights.scale.slice(),
		}
		this.#strict = strict
	}

	get digest(): Digest {
		return this.#digest
	}

	get record(): HeadRecord {
		return this.#record
	}

	/**
	 * Predicts the calibrated distribution over the head's labels.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code when the feature's length is not the head's width or it holds a
	 * value that is not finite.
	 *
	 * @param feature - A feature the backbone pooled at the record's depth
	 * @returns The probability of each label, in label order, summing to 1
	 */
	predict(feature: Float32Array): readonly number[] {
		const { matrix, bias, mean, scale } = this.#weights
		const width = mean.length
		if (feature.length !== width || !feature.every(Number.isFinite)) {
			throw new InferError(
				`A head over ${width} features reads a finite feature of ${width} values; it received ${feature.length}.`,
				{ code: 'ARGUMENT', context: { width, length: feature.length } },
			)
		}
		const { temperature, bias: shift } = this.#record.calibration
		const standard = Array.from(
			feature,
			(value, column) => (value - (mean[column] ?? 0)) / (scale[column] ?? 1),
		)
		const logits = Float64Array.from(bias, (offset, label) => {
			let sum = offset
			for (let column = 0; column < width; column += 1) {
				sum += (matrix[label * width + column] ?? 0) * (standard[column] ?? 0)
			}
			return sum / temperature + (shift[label] ?? 0)
		})
		const masses = computeMasses(logits, this.#strict)
		const total = masses.reduce((sum, mass) => sum + mass, 0)
		return Array.from(masses, (mass) => mass / total)
	}
}
