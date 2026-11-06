import { INTRINSICS, holds, isError } from '@orkestrel/contract'
import { DECISION_MODEL_ERROR_BRAND } from './constants.js'

/**
 * Reports an invalid decision recipe before a model accepts messages, or invalid records before they're counted.
 * @example
 * new DecisionModelError('Declare at least one recipe.').code // 'DEFINITION'
 */
export class DecisionModelError extends Error {
	readonly code = 'DEFINITION' as const

	constructor(message: string) {
		super(message)
		this.name = 'DecisionModelError'
		INTRINSICS.define(this, DECISION_MODEL_ERROR_BRAND, { value: this })
	}
}

/**
 * Checks whether an error carries the model definition error contract across copies.
 * @returns True if the own brand and declared members match; false otherwise.
 * @example
 * isDecisionModelError(new DecisionModelError('Invalid recipe.')) // true
 */
export function isDecisionModelError(value: unknown): value is DecisionModelError {
	return holds(() => {
		if (!isError(value) || INTRINSICS.prototype(value) === Error.prototype) return false
		const brand = INTRINSICS.describe(value, DECISION_MODEL_ERROR_BRAND)
		const code: unknown = INTRINSICS.reflect.read(value, 'code')
		const message: unknown = INTRINSICS.reflect.read(value, 'message')
		const stack: unknown = INTRINSICS.reflect.read(value, 'stack')
		return (
			brand?.value === value &&
			brand.writable === false &&
			brand.enumerable === false &&
			code === 'DEFINITION' &&
			typeof message === 'string' &&
			(stack === undefined || typeof stack === 'string')
		)
	})
}
