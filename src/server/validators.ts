import type {
	ArchitectureFamily,
	ExecutorContext,
	MatrixLayout,
	SequenceEntry,
	WeightFormat,
	WeightLayout,
} from '@src/core'
import type {
	BackwardReply,
	BackwardRequest,
	BackwardSetup,
	ForwardReply,
	ForwardRequest,
	ForwardSetup,
} from './types.js'
import {
	arrayOf,
	holds,
	instanceOf,
	isBoolean,
	isFiniteNumber,
	isFloat32Array,
	isNumber,
	isRecord,
	isSharedArrayBuffer,
	isString,
	isUint32Array,
	literalOf,
	orOf,
	recordOf,
	unionOf,
} from '@orkestrel/contract'
import {
	ARCHITECTURE_FAMILIES,
	GGUF_FORMATS,
	isAdapterOptions,
	isCacheState,
	isDeltaState,
	isOptimizerStep,
	isParameterState,
	isUnsharedFloat32Array,
	isPositiveInteger,
	isPrefillResult,
	isRoundResult,
	isScoreResult,
	isSectionOptions,
	isStepReading,
	isTokenSpan,
	isTrainPlan,
	INFER_ERROR_CODES,
	SHA256_PATTERN,
} from '@src/core'

/**
 * Checks whether a value is a matrix's place in a kernel memory: exactly its `offset`, its
 * `format`, a weight format, and its `rows`.
 *
 * @remarks
 * A weight format is a `GGUF_FORMATS` key other than `F16`, whose matrices widen on load.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isMatrixLayout({ offset: 4096, format: 'Q8_0', rows: 576 }) // true
 * isMatrixLayout({ offset: 4096, format: 'F16', rows: 576 }) // false
 * ```
 */
export function isMatrixLayout(value: unknown): value is MatrixLayout {
	return recordOf({
		offset: isNumber,
		format: (format: unknown): format is WeightFormat =>
			isString(format) && format !== 'F16' && Object.hasOwn(GGUF_FORMATS, format),
		rows: isNumber,
	})(value)
}

/**
 * Checks whether a value is a weight layout: exactly its `embedding` matrix, its `blocks`, each an
 * attention or a delta block's layout, its `norm`, and its `length`.
 *
 * @remarks
 * An attention block's layout holds exactly its `mixer`, `'attention'`, its `attention`,
 * `projection`, optional `query` and `key`, `output`, `feedforward`, `gate`, and `down`; a delta
 * block's holds exactly its `mixer`, `'delta'`, its `delta`, `projection`, `taps`, `bias`, `decay`,
 * `norm`, `output`, `feedforward`, `gate`, and `down`. Each matrix passes `isMatrixLayout`, and every
 * other member is a number.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isWeightLayout(computeWeightLayout(architecture, 128, tensors)) // true
 * isWeightLayout({ embedding, blocks: [{ mixer: 'conv' }], norm: 0, length: 8 }) // false
 * ```
 */
export function isWeightLayout(value: unknown): value is WeightLayout {
	return recordOf(
		{
			embedding: isMatrixLayout,
			output: isMatrixLayout,
			blocks: arrayOf(
				unionOf(
					recordOf(
						{
							mixer: literalOf('attention'),
							attention: isNumber,
							projection: arrayOf(isMatrixLayout),
							query: isNumber,
							key: isNumber,
							output: isMatrixLayout,
							feedforward: isNumber,
							gate: arrayOf(isMatrixLayout),
							down: isMatrixLayout,
							experts: recordOf({
								router: isMatrixLayout,
								gate: recordOf({
									offset: isNumber,
									format: (format: unknown): format is WeightFormat =>
										isString(format) && format !== 'F16' && Object.hasOwn(GGUF_FORMATS, format),
									rows: isNumber,
									experts: isNumber,
									stride: isNumber,
								}),
								up: recordOf({
									offset: isNumber,
									format: (format: unknown): format is WeightFormat =>
										isString(format) && format !== 'F16' && Object.hasOwn(GGUF_FORMATS, format),
									rows: isNumber,
									experts: isNumber,
									stride: isNumber,
								}),
								down: recordOf({
									offset: isNumber,
									format: (format: unknown): format is WeightFormat =>
										isString(format) && format !== 'F16' && Object.hasOwn(GGUF_FORMATS, format),
									rows: isNumber,
									experts: isNumber,
									stride: isNumber,
								}),
							}),
						},
						['query', 'key', 'experts'],
					),
					recordOf(
						{
							mixer: literalOf('delta'),
							delta: isNumber,
							projection: arrayOf(isMatrixLayout),
							taps: isNumber,
							bias: isNumber,
							decay: isNumber,
							norm: isNumber,
							output: isMatrixLayout,
							feedforward: isNumber,
							gate: arrayOf(isMatrixLayout),
							down: isMatrixLayout,
							experts: recordOf({
								router: isMatrixLayout,
								gate: recordOf({
									offset: isNumber,
									format: (format: unknown): format is WeightFormat =>
										isString(format) && format !== 'F16' && Object.hasOwn(GGUF_FORMATS, format),
									rows: isNumber,
									experts: isNumber,
									stride: isNumber,
								}),
								up: recordOf({
									offset: isNumber,
									format: (format: unknown): format is WeightFormat =>
										isString(format) && format !== 'F16' && Object.hasOwn(GGUF_FORMATS, format),
									rows: isNumber,
									experts: isNumber,
									stride: isNumber,
								}),
								down: recordOf({
									offset: isNumber,
									format: (format: unknown): format is WeightFormat =>
										isString(format) && format !== 'F16' && Object.hasOwn(GGUF_FORMATS, format),
									rows: isNumber,
									experts: isNumber,
									stride: isNumber,
								}),
							}),
						},
						['experts'],
					),
				),
			),
			norm: isNumber,
			length: isNumber,
		},
		['output'],
	)(value)
}

/**
 * Checks whether a value is an executor context: exactly its `memory`, its optional `module`, its
 * `strict` mode, its `architecture`, and its `limit`.
 *
 * @remarks
 * `memory` is a `WebAssembly.Memory` and `module` a `WebAssembly.Module`. The architecture holds
 * exactly its `family`, an `ARCHITECTURE_FAMILIES` key, its `dimension`, `layers`, `queries`,
 * `groups`, `head`, `rotary`, `width`, `vocabulary`, `theta`, and `epsilon`, each a number, an
 * optional `delta` of exactly its `interval`, `keys`, `values`, `head`, and `taps`, each a number,
 * and optional `sections`, a list of numbers.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isExecutorContext({ memory, strict: true, architecture, limit: 16 }) // true
 * isExecutorContext({ memory: memory.buffer, strict: true, architecture, limit: 16 }) // false
 * ```
 */
export function isExecutorContext(value: unknown): value is ExecutorContext {
	return recordOf(
		{
			memory: instanceOf(WebAssembly.Memory),
			module: instanceOf(WebAssembly.Module),
			strict: isBoolean,
			architecture: recordOf(
				{
					family: (family: unknown): family is ArchitectureFamily =>
						isString(family) && Object.hasOwn(ARCHITECTURE_FAMILIES, family),
					dimension: isNumber,
					layers: isNumber,
					queries: isNumber,
					groups: isNumber,
					head: isNumber,
					rotary: isNumber,
					width: isNumber,
					vocabulary: isNumber,
					theta: isNumber,
					epsilon: isNumber,
					delta: recordOf({
						interval: isNumber,
						keys: isNumber,
						values: isNumber,
						head: isNumber,
						taps: isNumber,
					}),
					sections: arrayOf(isNumber),
					moe: recordOf({
						experts: isNumber,
						active: isNumber,
					}),
					scales: recordOf({
						embedding: isNumber,
						attention: isNumber,
						residual: isNumber,
						logit: isNumber,
					}),
				},
				['delta', 'sections', 'moe', 'scales'],
			),
			limit: isNumber,
			offset: isNumber,
		},
		['module', 'offset'],
	)(value)
}

/**
 * Checks whether a value is a forward's sequence: a list whose every entry is a token id, a
 * number, or an image embedding of exactly its `grid`, its `values`, a `Float32Array`, and its
 * `digest`, a string.
 *
 * @remarks
 * A grid holds exactly its `width`, `height`, `columns`, and `rows`, each a number.
 *
 * @param value - The value to inspect
 * @returns True if the value is a list of those entries; false otherwise
 *
 * @example
 * ```ts
 * isForwardSequence([263, 0, 5]) // true
 * isForwardSequence([263, '0']) // false
 * ```
 */
export function isForwardSequence(value: unknown): value is readonly SequenceEntry[] {
	return arrayOf(
		orOf(
			isNumber,
			recordOf({
				grid: recordOf({ width: isNumber, height: isNumber, columns: isNumber, rows: isNumber }),
				values: isFloat32Array,
				digest: isString,
			}),
		),
	)(value)
}

/**
 * Checks whether a value is a forward worker's setup: exactly its `context`, an executor context
 * over a shared memory, its `weights`, a weight layout, its `host` options, its `stop`, a
 * `SharedArrayBuffer` of at least one 32-bit slot, and an optional `adapter` descriptor.
 *
 * @remarks
 * `host` holds at most its `size` and `timeout`, each a number, and `adapter`, when present, passes
 * `isAdapterOptions`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isForwardSetup({ context, weights, host: { size: 8 }, stop: new SharedArrayBuffer(4) }) // true
 * isForwardSetup({ context, weights, host: {}, stop: new ArrayBuffer(4) }) // false
 * ```
 */
export function isForwardSetup(value: unknown): value is ForwardSetup {
	return holds(
		() =>
			recordOf(
				{
					context: isExecutorContext,
					weights: isWeightLayout,
					host: recordOf({ size: isNumber, timeout: isNumber }, true),
					stop: isSharedArrayBuffer,
					adapter: isAdapterOptions,
					patch: isSectionOptions,
				},
				['adapter', 'patch'],
			)(value) &&
			value.stop.byteLength >= Int32Array.BYTES_PER_ELEMENT &&
			isSharedArrayBuffer(value.context.memory.buffer),
	)
}

/**
 * Checks whether a value is a thread forward's request: exactly its `id`, a positive integer, its
 * `command`, and the input that command carries, as `ForwardInputMap` maps it.
 *
 * @remarks
 * Each input holds exactly its command's members: `embed` its `tokens`, a list of numbers, and
 * `depth`; `predict` and `prefill` their `sequence`, as `isForwardSequence` reads it, and `past`;
 * `verify` those and `count`; `restore` its `state`, a delta state, and `count`; `save` its `rows`;
 * `load` its `state`, a cache copy; `shift` its `keep`, `discard`, and `rows`; `adapt` an empty
 * record, `{ digest, scale }`, or `{ adapter, scale? }`; and `destroy` none. Every count is a
 * number.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isForwardRequest({ id: 1, command: 'predict', input: { sequence: [263, 0, 5], past: 0 } }) // true
 * isForwardRequest({ id: 1, command: 'predict', input: { sequence: [263], past: 0, check } }) // false
 * ```
 */
export function isForwardRequest(value: unknown): value is ForwardRequest {
	return unionOf(
		recordOf({
			id: isPositiveInteger,
			command: literalOf('embed'),
			input: recordOf({ tokens: arrayOf(isNumber), depth: isNumber }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('predict', 'prefill'),
			input: recordOf({ sequence: isForwardSequence, past: isNumber }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('verify'),
			input: recordOf({ sequence: isForwardSequence, past: isNumber, count: isNumber }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('restore'),
			input: recordOf({ state: isDeltaState, count: isNumber }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('save'),
			input: recordOf({ rows: isNumber }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('load'),
			input: recordOf({ state: isCacheState }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('shift'),
			input: recordOf({ keep: isNumber, discard: isNumber, rows: isNumber }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('adapt'),
			input: unionOf(
				recordOf({}),
				recordOf({
					digest: (candidate): candidate is string =>
						isString(candidate) && SHA256_PATTERN.test(candidate),
					scale: isFiniteNumber,
				}),
				recordOf({ adapter: isAdapterOptions, scale: isFiniteNumber }, ['scale']),
			),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('section'),
			input: unionOf(recordOf({}), recordOf({ patch: isSectionOptions })),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('score'),
			input: recordOf({ sequence: isForwardSequence, prompt: isNumber }),
		}),
		recordOf({
			id: isPositiveInteger,
			command: literalOf('prefixes'),
			input: recordOf({ tokens: isUint32Array, depth: isNumber }),
		}),
		recordOf({ id: isPositiveInteger, command: literalOf('destroy'), input: recordOf({}) }),
	)(value)
}

/**
 * Checks whether a value is a forward worker's reply: exactly its `id`, a positive integer, its
 * `outcome`, and what that outcome carries.
 *
 * @remarks
 * A `value` reply carries an optional `value`: a `Float32Array` over an `ArrayBuffer` of its own, a
 * round result, a prefill result, or a cache copy. A `fault` reply carries its `fault` of exactly
 * its `code`, an `INFER_ERROR_CODES` member, its `message`, a string, and an optional `context`
 * record. A `block` reply carries nothing more.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isForwardReply({ id: 1, outcome: 'value', value: new Float32Array(9) }) // true
 * isForwardReply({ id: 1, outcome: 'fault', fault: { code: 'LOST', message: 'gone' } }) // false
 * ```
 */
export function isForwardReply(value: unknown): value is ForwardReply {
	return unionOf(
		recordOf(
			{
				id: isPositiveInteger,
				outcome: literalOf('value'),
				value: unionOf(
					isUnsharedFloat32Array,
					isRoundResult,
					isPrefillResult,
					isCacheState,
					isScoreResult,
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
		recordOf({ id: isPositiveInteger, outcome: literalOf('block') }),
	)(value)
}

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
			command: literalOf('step'),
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
					isFiniteNumber,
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
