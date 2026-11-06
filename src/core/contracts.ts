import type { ContractInterface } from '@orkestrel/contract'
import type { DecisionModelRecord } from './types.js'
import { createContract } from '@orkestrel/contract'
import { decisionModelRecordShape, decisionModelResultShape } from './shapers.js'

/**
 * Validates one kept record before its counts are read.
 * @example
 * decisionModelRecordContract.is({ message: 'a table for 5', recipe: 'booking' }) // true
 */
export const decisionModelRecordContract: ContractInterface<DecisionModelRecord> =
	createContract(decisionModelRecordShape)

/**
 * Validates a model result after JSON transport without trusting its evidence as input.
 * @example
 * decisionModelResultContract.is(null) // false
 */
export const decisionModelResultContract: ContractInterface<unknown> =
	createContract(decisionModelResultShape)
