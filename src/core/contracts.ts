import type { ContractInterface } from '@orkestrel/contract'
import { createContract } from '@orkestrel/contract'
import { modelResultShape } from './shapers.js'

/**
 * Validates a model result after JSON transport without trusting its evidence as input.
 * @example
 * modelResultContract.is(null) // false
 */
export const modelResultContract: ContractInterface<unknown> = createContract(modelResultShape)
