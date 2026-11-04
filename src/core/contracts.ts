import type { ContractInterface } from '@orkestrel/contract'
import { createContract } from '@orkestrel/contract'
import { decisionModelResultShape } from './shapers.js'

/**
 * Validates a model result after JSON transport without trusting its evidence as input.
 * @example
 * decisionModelResultContract.is(null) // false
 */
export const decisionModelResultContract: ContractInterface<unknown> =
	createContract(decisionModelResultShape)
