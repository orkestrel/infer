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
import { ambiguityShape, entityShape } from '@orkestrel/interpret'
import { programResultShape } from '@orkestrel/program'

/**
 * Describes the JSON decision result, including its replay inputs and evidence.
 * @example
 * createContract(modelResultShape).is(null) // false
 */
export const modelResultShape: ContractShape = objectShape(
	{
		status: literalShape(['decided', 'asked', 'undecided']),
		message: stringShape(),
		recipe: optionalShape(stringShape()),
		answers: recordShape(jsonShape()),
		basis: arrayShape(entityShape),
		questions: arrayShape(ambiguityShape),
		reasons: arrayShape(stringShape()),
		decision: optionalShape(literalShape(['approved', 'denied', 'submitted'])),
		result: optionalShape(programResultShape),
	},
	{ additionalProperties: true },
)
