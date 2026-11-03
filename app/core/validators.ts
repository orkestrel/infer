import type { ReasonResult } from '@orkestrel/reason'
import type { CostReply, CostRequest, CostWork } from './types.js'
import {
	arrayOf,
	holds,
	isArray,
	isRecord,
	isString,
	literalOf,
	recordOf,
	unionOf,
} from '@orkestrel/contract'
import { isQuantitativeDefinition, isReasonResult } from '@orkestrel/reason'

/** Checks whether a worker returned complete reasoning results. */
export function isCostResults(value: unknown): value is readonly ReasonResult[] {
	return arrayOf(isReasonResult)(value)
}

/** Checks whether a value carries a complete bounded work request. */
export function isCostWork(value: unknown): value is CostWork {
	return holds(() => {
		if (
			!recordOf({
				subjects: isArray,
				definition: isQuantitativeDefinition,
			})(value)
		)
			return false
		return value.subjects.length <= 512 && arrayOf(isRecord)(value.subjects)
	})
}

/** Checks whether a value carries a correlated worker request. */
export function isCostRequest(value: unknown): value is CostRequest {
	return recordOf({ id: isString, work: isCostWork })(value)
}

/** Checks whether a worker returned a complete correlated outcome. */
export function isCostReply(value: unknown): value is CostReply {
	return unionOf(
		recordOf({ id: isString, success: literalOf(true), results: isCostResults }),
		recordOf({ id: isString, success: literalOf(false), message: isString }),
	)(value)
}
