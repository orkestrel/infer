import {
	arrayShape,
	createContract,
	integerShape,
	literalShape,
	numberShape,
	objectShape,
	recordShape,
	stringShape,
} from '@orkestrel/contract'
import { SHA256_PATTERN } from './constants.js'

/**
 * Admits a head file's owned `orkestrel.*` record whole: every member `HeadRecord` declares, and
 * no other.
 *
 * @remarks
 * Each digest is 64 lowercase hexadecimal characters. `depth` is an integer of at least 1,
 * `pooling` is `'mean'`, `labels` holds at least two non-empty strings, `calibration.temperature`
 * is positive, `seed` is an integer, and each metric is a number. The label count matching the bias
 * count and the labels being distinct are checked beside the contract, by `readHeadRecord`.
 *
 * @example
 * ```ts
 * admitValue(headRecordContract, record).success // true for a whole record
 * ```
 */
export const headRecordContract = createContract(
	objectShape({
		base: stringShape({ pattern: SHA256_PATTERN }),
		depth: integerShape({ min: 1 }),
		pooling: literalShape(['mean']),
		signature: stringShape({ pattern: SHA256_PATTERN }),
		labels: arrayShape(stringShape({ min: 1 }), { min: 2 }),
		calibration: objectShape({
			temperature: numberShape({ over: 0 }),
			bias: arrayShape(numberShape()),
		}),
		dataset: stringShape({ pattern: SHA256_PATTERN }),
		seed: integerShape(),
		metrics: recordShape(numberShape()),
	}),
)
