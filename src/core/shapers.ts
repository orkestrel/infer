import type { ContractShape } from '@orkestrel/contract'
import {
	arrayShape,
	jsonShape,
	literalShape,
	objectShape,
	optionalShape,
	recordShape,
	stringShape,
	unionShape,
} from '@orkestrel/contract'
import {
	ambiguityShape,
	entityShape,
	INTERPRET_ERROR_CODES,
	INTERPRET_TEXT_LIMIT,
	numberRefusalsShape,
} from '@orkestrel/interpret'
import { DECISIONS, programResultShape } from '@orkestrel/program'
import { DECISION_MODEL_READER_CHECKS, DECISION_MODEL_STATUSES } from './constants.js'

/**
 * Describes a kept message bounded at the interpretation limit, with its confirmed recipe and known values.
 * @example
 * createContract(decisionModelRecordShape).is({ message: 'a table for 5' }) // true
 */
export const decisionModelRecordShape = objectShape({
	message: stringShape({ max: INTERPRET_TEXT_LIMIT }),
	recipe: optionalShape(stringShape({ min: 1 })),
	fields: optionalShape(recordShape(jsonShape())),
})

/**
 * Describes the reader's bounded per-field findings or failure preview.
 * @example Validate reader evidence
 * ```ts
 * import { createContract } from '@orkestrel/contract'
 * import { decisionModelReaderShape } from '@orkestrel/learn'
 *
 * createContract(decisionModelReaderShape).is({ status: 'read', fields: [] }) // true
 * ```
 */
export const decisionModelReaderShape: ContractShape = unionShape(
	objectShape({
		status: literalShape(['read']),
		fields: arrayShape(
			objectShape({
				field: stringShape(),
				failures: arrayShape(literalShape(DECISION_MODEL_READER_CHECKS)),
			}),
		),
	}),
	objectShape({
		status: literalShape(['failed']),
		reason: stringShape(),
		fields: arrayShape(
			objectShape({
				field: stringShape(),
				failures: arrayShape(literalShape(DECISION_MODEL_READER_CHECKS)),
			}),
		),
	}),
)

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
		normalized: optionalShape(stringShape({ max: INTERPRET_TEXT_LIMIT })),
		fault: optionalShape(
			objectShape({
				code: literalShape([
					...INTERPRET_ERROR_CODES.filter((code) => code === 'TEXT_LIMIT' || code === 'NO_RECIPE'),
					'SIGNAL',
				]),
			}),
		),
		reader: optionalShape(decisionModelReaderShape),
		questions: arrayShape(ambiguityShape),
		reasons: arrayShape(stringShape()),
		decision: optionalShape(literalShape(DECISIONS)),
		result: optionalShape(programResultShape),
	},
	{ additionalProperties: true },
)
