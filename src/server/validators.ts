import type { BackwardReply, BackwardRequest, BackwardSetup } from './types.js'
import {
	arrayOf,
	holds,
	isFiniteNumber,
	isNumber,
	isRecord,
	isSharedArrayBuffer,
	isString,
	literalOf,
	recordOf,
	unionOf,
} from '@orkestrel/contract'
import {
	INFER_ERROR_CODES,
	isAdapterOptions,
	isExecutorContext,
	isOptimizerStep,
	isParameterReading,
	isParameterState,
	isPositiveInteger,
	isSectionOptions,
	isStepReading,
	isTokenSpan,
	isTrainPlan,
	isWeightLayout,
	SHA256_PATTERN,
} from '@src/core'

/**
 * Checks whether a value is a backward worker's setup: a shared-memory executor context, a weight
 * layout, an optional base digest, kernel host options, and a shared stop slot.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `BackwardSetup`; false otherwise
 *
 * @example
 * ```ts
 * isBackwardSetup({ context, weights, host: {}, stop: new SharedArrayBuffer(4) }) // true
 * ```
 */
export function isBackwardSetup(value: unknown): value is BackwardSetup {
	return holds(
		() =>
			recordOf(
				{
					context: isExecutorContext,
					weights: isWeightLayout,
					base: (candidate): candidate is string =>
						isString(candidate) && SHA256_PATTERN.test(candidate),
					host: recordOf({ size: isNumber, timeout: isNumber }, true),
					stop: isSharedArrayBuffer,
				},
				['base'],
			)(value) &&
			value.stop.byteLength >= Int32Array.BYTES_PER_ELEMENT &&
			isSharedArrayBuffer(value.context.memory.buffer),
	)
}

/**
 * Checks whether a value is a thread backward's request carrying a positive integer id, a command,
 * and that command's validated input.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `BackwardRequest`; false otherwise
 *
 * @example
 * ```ts
 * isBackwardRequest({ id: 1, command: 'zero', input: {} }) // true
 * ```
 */
export function isBackwardRequest(value: unknown): value is BackwardRequest {
	return unionOf(
		recordOf({
			id: isPositiveInteger,
			command: literalOf('configure'),
			input: recordOf({ plan: isTrainPlan }),
		}),
		recordOf({ id: isPositiveInteger, command: literalOf('zero'), input: recordOf({}) }),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('accumulate'),
			input: recordOf({ example: isTokenSpan }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('batch'),
			input: recordOf({ examples: arrayOf(isTokenSpan) }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('step'),
			input: recordOf({ update: isOptimizerStep }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('measure'),
			input: recordOf({ update: isOptimizerStep }),
		}),
		recordOf({ id: isPositiveInteger, command: literalOf('snapshot'), input: recordOf({}) }),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('restore'),
			input: recordOf({ states: arrayOf(isParameterState) }),
		}),
		recordOf({ id: isPositiveInteger, command: literalOf('export'), input: recordOf({}) }),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('abort'),
			input: recordOf({ target: isPositiveInteger }),
		}),
		recordOf({ id: isPositiveInteger, command: literalOf('destroy'), input: recordOf({}) }),
	)(value)
}

/**
 * Checks whether a value is a backward worker's reply: a value reply or a fault reply.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `BackwardReply`; false otherwise
 *
 * @example
 * ```ts
 * isBackwardReply({ id: 1, outcome: 'value', value: 0.25 }) // true
 * ```
 */
export function isBackwardReply(value: unknown): value is BackwardReply {
	return unionOf(
		recordOf(
			{
				id: isPositiveInteger,
				outcome: literalOf('value'),
				value: unionOf(
					isStepReading,
					arrayOf(isStepReading),
					isFiniteNumber,
					arrayOf(isParameterReading),
					arrayOf(isParameterState),
					isAdapterOptions,
					isSectionOptions,
				),
			},
			['value'],
		),
		recordOf({
			id: isPositiveInteger,
			outcome: literalOf('fault'),
			fault: recordOf(
				{ code: literalOf(INFER_ERROR_CODES), message: isString, context: isRecord },
				['context'],
			),
		}),
	)(value)
}
