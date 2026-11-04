import type { RegressionErrorCode } from './types.js'
import { INTRINSICS, holds, isError } from '@orkestrel/contract'
import { MODEL_ERROR_BRAND, REGRESSION_ERROR_BRAND, REGRESSION_ERROR_CODES } from './constants.js'

/**
 * Reports a refused numerical boundary with a stable code.
 * @example
 * throw new RegressionError('Expected a finite feature vector.', 'INPUT')
 */
export class RegressionError extends Error {
	readonly code: RegressionErrorCode

	constructor(message: string, code: RegressionErrorCode) {
		super(message)
		this.name = 'RegressionError'
		this.code = code
		INTRINSICS.define(this, REGRESSION_ERROR_BRAND, { value: this })
	}
}

/**
 * Checks whether an error carries the numerical contract across module copies.
 * @returns True if the own brand and declared members match; false otherwise.
 * @example
 * isRegressionError(new RegressionError('Invalid input.', 'INPUT')) // true
 */
export function isRegressionError(value: unknown): value is RegressionError {
	return holds(() => {
		if (!isError(value) || INTRINSICS.prototype(value) === Error.prototype) return false
		const brand = INTRINSICS.describe(value, REGRESSION_ERROR_BRAND)
		const code: unknown = INTRINSICS.reflect.read(value, 'code')
		const message: unknown = INTRINSICS.reflect.read(value, 'message')
		const stack: unknown = INTRINSICS.reflect.read(value, 'stack')
		return (
			brand?.value === value &&
			brand.writable === false &&
			brand.enumerable === false &&
			REGRESSION_ERROR_CODES.some((candidate) => candidate === code) &&
			typeof message === 'string' &&
			(stack === undefined || typeof stack === 'string')
		)
	})
}

/**
 * Reports an invalid decision recipe before a model accepts messages.
 * @example
 * new ModelError('Declare at least one recipe.').code // 'DEFINITION'
 */
export class ModelError extends Error {
	readonly code = 'DEFINITION' as const

	constructor(message: string) {
		super(message)
		this.name = 'ModelError'
		INTRINSICS.define(this, MODEL_ERROR_BRAND, { value: this })
	}
}

/**
 * Checks whether an error carries the model definition error contract across copies.
 * @returns True if the own brand and declared members match; false otherwise.
 * @example
 * isModelError(new ModelError('Invalid recipe.')) // true
 */
export function isModelError(value: unknown): value is ModelError {
	return holds(() => {
		if (!isError(value) || INTRINSICS.prototype(value) === Error.prototype) return false
		const brand = INTRINSICS.describe(value, MODEL_ERROR_BRAND)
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
