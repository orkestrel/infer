import type { ContractShape } from '@orkestrel/contract'
import {
	arrayShape,
	jsonShape,
	literalShape,
	objectShape,
	optionalShape,
	recordShape,
	stringShape,
} from '@orkestrel/contract'
import { ambiguityShape, entityShape, numberRefusalsShape } from '@orkestrel/interpret'
import { DECISIONS, programResultShape } from '@orkestrel/program'
import { DECISION_MODEL_STATUSES } from './constants.js'

/**
 * Describes the JSON decision result, including its replay inputs and evidence.
 * @example
 * createContract(decisionModelResultShape).is(null) // false
 */
export const decisionModelResultShape: ContractShape = objectShape(
	{
		status: literalShape(DECISION_MODEL_STATUSES),
		message: stringShape(),
		recipe: optionalShape(stringShape()),
		answers: recordShape(jsonShape()),
		basis: arrayShape(entityShape),
		refusals: optionalShape(numberRefusalsShape),
		questions: arrayShape(ambiguityShape),
		reasons: arrayShape(stringShape()),
		decision: optionalShape(literalShape(DECISIONS)),
		result: optionalShape(programResultShape),
	},
	{ additionalProperties: true },
)
