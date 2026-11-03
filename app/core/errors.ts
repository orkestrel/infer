import type { CostErrorCode } from './types.js'
import { COST_ERROR_BRAND, COST_ERRORS } from './constants.js'

/** Reports a coded application failure without changing execution results. */
export class CostError extends Error {
	readonly code: CostErrorCode

	constructor(message: string, code: CostErrorCode) {
		super(message)
		this.name = 'CostError'
		this.code = code
		Object.defineProperty(this, COST_ERROR_BRAND, { value: this })
	}
}

/** Checks whether an error retains this application's identity and declared code. */
export function isCostError(value: unknown): value is CostError {
	try {
		return (
			value instanceof Error &&
			Object.getPrototypeOf(value) !== Error.prototype &&
			Object.getOwnPropertyDescriptor(value, COST_ERROR_BRAND)?.value === value &&
			'code' in value &&
			COST_ERRORS.some((code) => value.code === code)
		)
	} catch {
		return false
	}
}
