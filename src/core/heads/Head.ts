import type { Digest, HeadInterface, HeadRecord, HeadWeights } from '../types.js'
import { SHA256_PATTERN } from '../constants.js'
import { LearnError } from '../errors.js'
import { admitHeadRecord, checkHeadWeights, exponentiate } from '../helpers.js'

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
 * const head = new Head(digest, record, weights, false)
 * head.predict(feature) // one probability per label, summing to 1
 * ```
 */
export class Head implements HeadInterface {
	readonly #digest: Digest
	readonly #record: HeadRecord
	readonly #weights: HeadWeights
	readonly #strict: boolean

	/**
	 * Creates a head from its file's digest, its record, and its weights.
	 *
	 * @param digest - The digest of the head file
	 * @param record - The head's `orkestrel.*` record
	 * @param weights - The head's weights, one row per label
	 * @param strict - If `true`, the softmax exponentiates through `exponentiate`; if `false`, through
	 * `Math.exp`
	 */
	constructor(digest: Digest, record: HeadRecord, weights: HeadWeights, strict: boolean) {
		if (!SHA256_PATTERN.test(digest)) {
			throw new LearnError('A head digest is 64 lowercase hexadecimal characters.', {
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
			throw new LearnError(
				`A head over ${width} features reads a finite feature of ${width} values; it received ${feature.length}.`,
				{ code: 'ARGUMENT', context: { width, length: feature.length } },
			)
		}
		const { temperature, bias: shift } = this.#record.calibration
		const standard = Array.from(
			feature,
			(value, column) => (value - (mean[column] ?? 0)) / (scale[column] ?? 1),
		)
		const logits = Array.from(bias, (offset, label) => {
			let sum = offset
			for (let column = 0; column < width; column += 1) {
				sum += (matrix[label * width + column] ?? 0) * (standard[column] ?? 0)
			}
			return sum / temperature + (shift[label] ?? 0)
		})
		const peak = Math.max(...logits)
		const masses = logits.map((logit) =>
			this.#strict ? exponentiate(logit - peak) : Math.exp(logit - peak),
		)
		const total = masses.reduce((sum, mass) => sum + mass, 0)
		return masses.map((mass) => mass / total)
	}
}
