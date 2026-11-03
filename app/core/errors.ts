import type { CostErrorCode } from './types.js'
import { INTRINSICS, holds, isError } from '@orkestrel/contract'
import { COST_ERROR_BRAND, COST_ERRORS } from './constants.js'

/** Reports a coded application failure without changing execution results. */
export class CostError extends Error {
	readonly code: CostErrorCode

	constructor(message: string, code: CostErrorCode) {
		super(message)
		this.name = 'CostError'
		this.code = code
		INTRINSICS.define(this, COST_ERROR_BRAND, { value: this })
	}
}

/** Checks whether an error retains this application's identity and declared code. */
export function isCostError(value: unknown): value is CostError {
	return holds(() => {
		if (!isError(value) || INTRINSICS.prototype(value) === Error.prototype) return false
		const brand = INTRINSICS.describe(value, COST_ERROR_BRAND)
		const code: unknown = INTRINSICS.reflect.read(value, 'code')
		const message: unknown = INTRINSICS.reflect.read(value, 'message')
		const stack: unknown = INTRINSICS.reflect.read(value, 'stack')
		return (
			brand?.value === value &&
			brand.writable === false &&
			brand.enumerable === false &&
			COST_ERRORS.some((candidate) => candidate === code) &&
			typeof message === 'string' &&
			(stack === undefined || typeof stack === 'string')
		)
	})
}
