import type { ThinkingReplay } from '@orkestrel/agent'
import type {
	AdapterGroup,
	AdapterOptions,
	AdapterPair,
	AdapterSlot,
	AdapterTarget,
	AdvanceResult,
	ArchitectureScales,
	BatchPage,
	BaseImportSource,
	BaseQuantizeInput,
	BatchStats,
	ByteSourceInterface,
	CacheFormat,
	CacheState,
	ClosureField,
	ClosureMaskState,
	ClosureRule,
	CLIPTokenizerInterface,
	CompactDither,
	DeltaSnapshot,
	DeltaState,
	DiffuserAdapterInterface,
	DiffuserAdapterPair,
	DiffuserAdapterTarget,
	DiffuserInterface,
	DiffuserLatent,
	DiffuserSchedule,
	DiffuserSource,
	DiffuserStep,
	DiffuserTokenizerSource,
	DrafterInterface,
	EncoderInterface,
	ExecutorContext,
	ExpertPagerInterface,
	ForwardFault,
	ForwardInterface,
	ForwardReply,
	ForwardRequest,
	ForwardResult,
	ForwardSetup,
	MatrixLayout,
	MoEBlock,
	OptimizerStep,
	PackedCacheWire,
	ParameterReading,
	ParameterScale,
	ParameterState,
	PassBank,
	PDFEncodePageOptions,
	PDFEncodePagesOptions,
	PDFExtractPagesOptions,
	PDFJobPoolInterface,
	PDFRenderImagesOptions,
	MaskInterface,
	MaskState,
	PrefillResult,
	QuantizationFormat,
	QuantizationRecipe,
	RoundResult,
	SchemaGrammar,
	ProseMaskState,
	SchemaMaskState,
	ScoreResult,
	SectionEntry,
	SectionFormat,
	SectionOptions,
	SectionTarget,
	SelectForwardInterface,
	SelectResult,
	SequenceEntry,
	ShiftOptions,
	SpanMaskState,
	StackedTarget,
	StepReading,
	TextRange,
	ThinkOptions,
	ThinkUsage,
	ThreadProgram,
	TokenSpan,
	TrainAdapterPlan,
	TrainPlan,
	TrainSectionPlan,
	WeightFormat,
	WeightLayout,
} from './types.js'
import {
	andOf,
	arrayOf,
	holds,
	instanceOf,
	isArray,
	isArrayBuffer,
	isBoolean,
	isFiniteNumber,
	isFloat32Array,
	isFunction,
	isInteger,
	isMap,
	isNonEmptyString,
	isNonNegativeInteger,
	isNull,
	isNumber,
	isObject,
	isRecord,
	isSafeInteger,
	isSharedArrayBuffer,
	isString,
	isUint32Array,
	isUint8Array,
	isUndefined,
	keyOf,
	literalOf,
	mapOf,
	objectOf,
	recordOf,
	unionOf,
} from '@orkestrel/contract'
import { THINK_CLOSE } from '@orkestrel/agent'
import { PDF_GRID_PRESET_TOKENS } from '@orkestrel/pdf'
import { isTimeoutSignal } from '@orkestrel/timeout'
import {
	ADAPTER_GROUPS,
	ADAPTER_SLOTS,
	ADAPTER_TARGETS,
	ADAPTER_TARGET_SPECS,
	ARCHITECTURE_FAMILIES,
	BATCH_BLOCK,
	CACHE_FORMATS,
	DIFFUSER_ADAPTER_TARGETS,
	FORWARD_RUNTIMES,
	GGUF_FORMATS,
	INFER_ERROR_CODES,
	QUANTIZATION_FORMATS,
	QUANTIZATION_RECIPES,
	SECTION_FORMATS,
	SECTION_TARGETS,
	SECTION_TARGET_SUFFIXES,
	SEED_LIMIT,
	SHA256_PATTERN,
	STACKED_TARGETS,
} from './constants.js'
import { matchesClosureFieldOverlap } from './helpers.js'

/**
 * Checks whether a value is absent from a JSON document: `undefined` or `null`.
 *
 * @param value - The value to inspect
 * @returns True if the value is `undefined` or `null`; false otherwise
 *
 * @example
 * ```ts
 * isAbsent(null) // true
 * isAbsent(0) // false
 * ```
 */
export function isAbsent(value: unknown): value is null | undefined {
	return isUndefined(value) || isNull(value)
}

/**
 * Checks whether a value is a safe integer above zero.
 *
 * @param value - The value to inspect
 * @returns True if the value is a positive safe integer; false otherwise
 *
 * @example
 * ```ts
 * isPositiveInteger(576) // true
 * isPositiveInteger(0) // false
 * ```
 */
export function isPositiveInteger(value: unknown): value is number {
	return isNumber(value) && Number.isSafeInteger(value) && value > 0
}

/**
 * Checks whether a value is a finite number above zero.
 *
 * @param value - The value to inspect
 * @returns True if the value is finite and positive; false otherwise
 *
 * @example
 * ```ts
 * isPositiveNumber(1e-5) // true
 * isPositiveNumber(Infinity) // false
 * ```
 */
export function isPositiveNumber(value: unknown): value is number {
	return isNumber(value) && Number.isFinite(value) && value > 0
}

/**
 * Checks whether a value is a sampler seed: an integer from 0 to `SEED_LIMIT`.
 *
 * @param value - The value to inspect
 * @returns True if the value is an integer from 0 to 2³² − 1; false otherwise
 *
 * @example
 * ```ts
 * isSeed(7) // true
 * isSeed(2 ** 32) // false
 * ```
 */
export function isSeed(value: unknown): value is number {
	return isInteger(value) && value >= 0 && value <= SEED_LIMIT
}

/**
 * Checks whether a value is a sampler temperature: a finite number of at least 0.
 *
 * @param value - The value to inspect
 * @returns True if the value is finite and at least 0; false otherwise
 *
 * @example
 * ```ts
 * isTemperature(0.8) // true
 * isTemperature(-0.5) // false
 * ```
 */
export function isTemperature(value: unknown): value is number {
	return isFiniteNumber(value) && value >= 0
}

/**
 * Checks whether a value is a top-p threshold: a number above 0 and at most 1.
 *
 * @param value - The value to inspect
 * @returns True if the value is above 0 and at most 1; false otherwise
 *
 * @example
 * ```ts
 * isTopP(0.9) // true
 * isTopP(0) // false
 * ```
 */
export function isTopP(value: unknown): value is number {
	return isPositiveNumber(value) && value <= 1
}

/**
 * Checks whether a value is a min-p threshold: a finite number from 0 through 1, inclusive.
 *
 * @param value - The value to inspect
 * @returns True if the value is a finite number from 0 through 1; false otherwise
 *
 * @example
 * ```ts
 * isMinP(0.05) // true
 * isMinP(1.1) // false
 * ```
 */
export function isMinP(value: unknown): value is number {
	return isFiniteNumber(value) && value >= 0 && value <= 1
}

/**
 * Checks whether a value is a valid token logit-bias map: a plain record whose keys are canonical
 * non-negative safe integer token ids and whose values are finite numbers or `-Infinity`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid token logit-bias map; false otherwise
 *
 * @example
 * ```ts
 * isLogitBias({ 0: -Infinity, 4: 1.5 }) // true
 * isLogitBias({ 0: Number.POSITIVE_INFINITY }) // false
 * ```
 */
export function isLogitBias(value: unknown): value is Readonly<Record<number, number>> {
	return holds(() => {
		if (!isRecord(value)) return false
		return Object.entries(value).every(([key, entry]) => {
			if (!/^(?:0|[1-9][0-9]*)$/u.test(key)) return false
			const id = Number(key)
			if (!Number.isSafeInteger(id)) return false
			return isNumber(entry) && (Number.isFinite(entry) || entry === Number.NEGATIVE_INFINITY)
		})
	})
}

/**
 * Checks whether a value is a declared stored-thinking replay policy: `'none'`, `'turn'`, or `'all'`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ThinkingReplay`; false otherwise
 *
 * @example
 * ```ts
 * isThinkingReplay('turn') // true
 * isThinkingReplay('full') // false
 * ```
 */
export function isThinkingReplay(value: unknown): value is ThinkingReplay {
	return value === 'none' || value === 'turn' || value === 'all'
}

/**
 * Checks whether a value is a valid `ThinkOptions` record with an optional non-negative safe
 * integer `limit` and `reserve`, and an optional non-empty `cue` without the closing think tag.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ThinkOptions` record; false otherwise
 *
 * @example
 * ```ts
 * isThinkOptions({ reserve: 512, cue: 'I will answer now.' }) // true
 * isThinkOptions({ limit: -1 }) // false
 * ```
 */
export function isThinkOptions(value: unknown): value is ThinkOptions {
	return holds(() =>
		recordOf(
			{
				limit: andOf(isNonNegativeInteger, isSafeInteger),
				reserve: andOf(isNonNegativeInteger, isSafeInteger),
				cue: (cue): cue is string => isNonEmptyString(cue) && !cue.includes(THINK_CLOSE),
			},
			['limit', 'reserve', 'cue'],
		)(value),
	)
}

/**
 * Checks whether a value is a `ThinkUsage` carrying non-negative safe integer `tokens` and `forced`
 * counts and a boolean `cut`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ThinkUsage`; false otherwise
 *
 * @example
 * ```ts
 * isThinkUsage({ tokens: 494, cut: true, forced: 18 }) // true
 * isThinkUsage({ tokens: -1, cut: true, forced: 18 }) // false
 * ```
 */
export function isThinkUsage(value: unknown): value is ThinkUsage {
	return holds(() =>
		recordOf({
			tokens: andOf(isNonNegativeInteger, isSafeInteger),
			cut: isBoolean,
			forced: andOf(isNonNegativeInteger, isSafeInteger),
		})(value),
	)
}

/**
 * Checks whether a value is a valid `ShiftOptions` record with an optional non-negative integer
 * `keep` count and an optional positive integer `discard` count.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ShiftOptions` record; false otherwise
 *
 * @example
 * ```ts
 * isShiftOptions({ keep: 4, discard: 8 }) // true
 * isShiftOptions({ keep: -1 }) // false
 * ```
 */
export function isShiftOptions(value: unknown): value is ShiftOptions {
	return holds(() =>
		recordOf(
			{
				keep: andOf(isNonNegativeInteger, isSafeInteger),
				discard: isPositiveInteger,
			},
			['keep', 'discard'],
		)(value),
	)
}

/**
 * Checks whether a value satisfies the structural `DrafterInterface` contract (an object carrying
 * `digest` and `base` strings, a positive `count`, and `propose` and `destroy` functions).
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `DrafterInterface`; false otherwise
 *
 * @example
 * ```ts
 * isDrafter(null) // false
 * ```
 */
export function isDrafter(value: unknown): value is DrafterInterface {
	return holds(() => {
		if (!isObject(value)) return false
		const digest: unknown = Reflect.get(value, 'digest')
		const base: unknown = Reflect.get(value, 'base')
		const count: unknown = Reflect.get(value, 'count')
		const propose: unknown = Reflect.get(value, 'propose')
		const destroy: unknown = Reflect.get(value, 'destroy')
		return (
			isString(digest) &&
			isString(base) &&
			isPositiveInteger(count) &&
			isFunction(propose) &&
			isFunction(destroy)
		)
	})
}

/**
 * Checks whether a value satisfies the structural `EncoderInterface` contract: an object carrying a
 * projector with positive integer `patch` and `merge`, a `digest` string, a `strict` boolean, a
 * positive integer `limit`, and `encode` and `destroy` functions.
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `EncoderInterface`; false otherwise
 *
 * @example
 * ```ts
 * isEncoder(await createEncoder(source, { executor })) // true
 * isEncoder({ limit: 1024 }) // false
 * ```
 */
export function isEncoder(value: unknown): value is EncoderInterface {
	return holds(() => {
		if (!isObject(value)) return false
		const projector: unknown = Reflect.get(value, 'projector')
		const digest: unknown = Reflect.get(value, 'digest')
		const strict: unknown = Reflect.get(value, 'strict')
		const limit: unknown = Reflect.get(value, 'limit')
		const encode: unknown = Reflect.get(value, 'encode')
		const destroy: unknown = Reflect.get(value, 'destroy')
		return (
			isObject(projector) &&
			isPositiveInteger(Reflect.get(projector, 'patch')) &&
			isPositiveInteger(Reflect.get(projector, 'merge')) &&
			isString(digest) &&
			isBoolean(strict) &&
			isPositiveInteger(limit) &&
			isFunction(encode) &&
			isFunction(destroy)
		)
	})
}

/**
 * Checks whether a value satisfies the structural `ExpertPagerInterface` contract: an object
 * carrying a `stage` function and, where present, a `verify` function.
 *
 * @remarks
 * The pager is a foreign implementation, so the guard reads each member once, admits any object
 * that carries them, a class instance included, and checks no other member.
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `ExpertPagerInterface`; false otherwise
 *
 * @example
 * ```ts
 * isExpertPager({ stage: (layer: number, experts: readonly number[]) => undefined }) // true
 * isExpertPager({ verify: () => ({ hits: 0, misses: 0 }) }) // false
 * ```
 */
export function isExpertPager(value: unknown): value is ExpertPagerInterface {
	return holds(() => {
		if (!isObject(value)) return false
		const stage: unknown = Reflect.get(value, 'stage')
		const verify: unknown = Reflect.get(value, 'verify')
		return isFunction(stage) && (isUndefined(verify) || isFunction(verify))
	})
}

/**
 * Checks whether a value is a valid `PDFRenderImagesOptions` record: optional `pages` of
 * non-negative safe integers, an optional `preset` that `PDF_GRID_PRESET_TOKENS` names, optional
 * positive integer `tokens` and `align`, and an optional `limits` record, with no other key.
 *
 * @remarks
 * `limits` is checked as a record only; the PDF reader refuses a malformed cap inside it with its
 * own `LIMIT` error when the document opens.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `PDFRenderImagesOptions` record; false otherwise
 *
 * @example
 * ```ts
 * isPDFRenderImagesOptions({ pages: [0, 2], preset: 'dense' }) // true
 * isPDFRenderImagesOptions({ pages: [-1] }) // false
 * ```
 */
export function isPDFRenderImagesOptions(value: unknown): value is PDFRenderImagesOptions {
	return holds(() =>
		recordOf(
			{
				pages: arrayOf(andOf(isNonNegativeInteger, isSafeInteger)),
				preset: keyOf(PDF_GRID_PRESET_TOKENS),
				tokens: isPositiveInteger,
				align: isPositiveInteger,
				limits: isRecord,
			},
			['pages', 'preset', 'tokens', 'align', 'limits'],
		)(value),
	)
}

/**
 * Checks whether a value satisfies the structural `PDFJobPoolInterface` contract: an object
 * carrying an `enqueue` function.
 *
 * @remarks
 * The pool is a foreign implementation (`createPDFNodeWorker` or `createPDFWebWorker`), so the guard
 * accepts plain records and class instances alike without checking extra members.
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `PDFJobPoolInterface`; false otherwise
 *
 * @example
 * ```ts
 * isPDFJobPool({ enqueue: async () => ({ operation: 'count', count: 1, version: '1.7' }) }) // true
 * isPDFJobPool({}) // false
 * ```
 */
export function isPDFJobPool(value: unknown): value is PDFJobPoolInterface {
	return holds(() => isObject(value) && isFunction(Reflect.get(value, 'enqueue')))
}

/**
 * Checks whether a value is a valid `PDFEncodePageOptions` record: an optional `preset` that
 * `PDF_GRID_PRESET_TOKENS` names and optional positive integer `tokens`, with no other key.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `PDFEncodePageOptions` record; false otherwise
 *
 * @example
 * ```ts
 * isPDFEncodePageOptions({ preset: 'dense' }) // true
 * isPDFEncodePageOptions({ align: 32 }) // false
 * ```
 */
export function isPDFEncodePageOptions(value: unknown): value is PDFEncodePageOptions {
	return holds(() =>
		recordOf(
			{
				preset: keyOf(PDF_GRID_PRESET_TOKENS),
				tokens: isPositiveInteger,
			},
			['preset', 'tokens'],
		)(value),
	)
}

/**
 * Checks whether a value is a valid `PDFEncodePagesOptions` record: optional `pages` of
 * non-negative safe integers, an optional `preset` that `PDF_GRID_PRESET_TOKENS` names, optional
 * positive integer `tokens`, an optional `limits` record, and an optional `pool` satisfying
 * `PDFJobPoolInterface`, with no other key.
 *
 * @remarks
 * `limits` is checked as a record only; the PDF reader refuses a malformed cap inside it with its
 * own `LIMIT` error when the document opens.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `PDFEncodePagesOptions` record; false otherwise
 *
 * @example
 * ```ts
 * isPDFEncodePagesOptions({ pages: [0], tokens: 300 }) // true
 * isPDFEncodePagesOptions({ align: 32 }) // false
 * ```
 */
export function isPDFEncodePagesOptions(value: unknown): value is PDFEncodePagesOptions {
	return holds(() =>
		recordOf(
			{
				pages: arrayOf(andOf(isNonNegativeInteger, isSafeInteger)),
				preset: keyOf(PDF_GRID_PRESET_TOKENS),
				tokens: isPositiveInteger,
				limits: isRecord,
				pool: isPDFJobPool,
			},
			['pages', 'preset', 'tokens', 'limits', 'pool'],
		)(value),
	)
}

/**
 * Checks whether a value is a valid `PDFExtractPagesOptions` record: every `PDFEncodePagesOptions`
 * field plus an optional `categories` array of `'blank' | 'scanned' | 'digital' | 'mixed'`, with no
 * other key.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `PDFExtractPagesOptions` record; false otherwise
 *
 * @example
 * ```ts
 * isPDFExtractPagesOptions({ categories: ['scanned', 'mixed'] }) // true
 * isPDFExtractPagesOptions({ categories: ['other'] }) // false
 * ```
 */
export function isPDFExtractPagesOptions(value: unknown): value is PDFExtractPagesOptions {
	return holds(() =>
		recordOf(
			{
				pages: arrayOf(andOf(isNonNegativeInteger, isSafeInteger)),
				preset: keyOf(PDF_GRID_PRESET_TOKENS),
				tokens: isPositiveInteger,
				limits: isRecord,
				pool: isPDFJobPool,
				categories: arrayOf(literalOf('blank', 'scanned', 'digital', 'mixed')),
			},
			['pages', 'preset', 'tokens', 'limits', 'pool', 'categories'],
		)(value),
	)
}

/**
 * Checks whether a value is a stop string: a string of at least one character in well-formed
 * UTF-16.
 *
 * @remarks
 * `buildCompletion` and `checkProviderOptions` refuse each stop string this returns false for.
 *
 * @param value - The value to inspect
 * @returns True if the value is a non-empty string that holds no lone surrogate; false otherwise
 *
 * @example
 * ```ts
 * isStop('\nUser:') // true
 * isStop('\uD800') // false
 * ```
 */
export function isStop(value: unknown): value is string {
	return isNonEmptyString(value) && value.isWellFormed()
}

/**
 * Checks whether a value is a list of non-negative safe integers.
 *
 * @param value - The value to inspect
 * @returns True if the value is an array whose every element is a non-negative safe integer; false
 * otherwise
 *
 * @example
 * ```ts
 * isIntegerList([576, 49152]) // true
 * isIntegerList([1.5]) // false
 * ```
 */
export function isIntegerList(value: unknown): value is readonly number[] {
	return arrayOf(andOf(isNonNegativeInteger, isSafeInteger))(value)
}

/**
 * Checks whether a value is a thread program record: exactly one own member, `source`, holding a
 * non-empty string.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record whose only member is a non-empty `source` string; false
 * otherwise
 *
 * @example
 * ```ts
 * isThreadProgram({ source: 'function serveThread(setup, post) {}' }) // true
 * isThreadProgram({ source: '', name: 'fit' }) // false
 * ```
 */
export function isThreadProgram(value: unknown): value is ThreadProgram {
	return recordOf({ source: isNonEmptyString })(value)
}

/**
 * Checks whether a value is a `Float32Array` over an `ArrayBuffer` of its own, such as a forward's
 * fresh result array, rather than over a `SharedArrayBuffer`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a `Float32Array` whose buffer is an `ArrayBuffer`; false otherwise
 *
 * @example
 * ```ts
 * isUnsharedFloat32Array(new Float32Array(4)) // true
 * isUnsharedFloat32Array(new Float32Array(new SharedArrayBuffer(16))) // false
 * ```
 */
export function isUnsharedFloat32Array(value: unknown): value is Float32Array<ArrayBuffer> {
	return holds(() => isFloat32Array(value) && isArrayBuffer(value.buffer))
}

/**
 * Checks whether a value is a delta state record: exactly its `past`, a non-negative integer, and
 * its `windows` and `matrices`, each a list of `Float32Array` copies.
 *
 * @remarks
 * It reads the record's shape, never the arrays' lengths against a base, which a forward's layout
 * fixes.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isDeltaState({ past: 3, windows: [new Float32Array(8)], matrices: [new Float32Array(16)] }) // true
 * isDeltaState({ past: -1, windows: [], matrices: [] }) // false
 * ```
 */
export function isDeltaState(value: unknown): value is DeltaState {
	return recordOf({
		past: isNonNegativeInteger,
		windows: arrayOf(isFloat32Array),
		matrices: arrayOf(isFloat32Array),
	})(value)
}

/**
 * Checks whether a value is a resting `DeltaSnapshot` record in `'F16'`, `'F32'`, or opt-in `'Q8_0'`
 * format with matching window and matrix counts per block.
 *
 * @remarks
 * An `'F16'` record holds `Uint16Array` entries, an `'F32'` record `Float32Array` entries, and a
 * `'Q8_0'` record `Uint8Array` entries over a plain `ArrayBuffer`, so a `Uint8Array` over a
 * `SharedArrayBuffer` is refused. The check reads no entry's length against a target state.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `DeltaSnapshot`; false otherwise
 *
 * @example
 * ```ts
 * isDeltaSnapshot({ past: 2, format: 'F16', windows: [new Uint16Array(4)], matrices: [new Uint16Array(8)] }) // true
 * isDeltaSnapshot({ past: 2, format: 'Q8_0', windows: [new Uint8Array(6)], matrices: [new Uint8Array(10)] }) // true
 * isDeltaSnapshot({ past: -1, format: 'F32', windows: [], matrices: [] }) // false
 * ```
 */
export function isDeltaSnapshot(value: unknown): value is DeltaSnapshot {
	const f16 = recordOf({
		past: isNonNegativeInteger,
		format: literalOf(['F16']),
		windows: arrayOf((entry): entry is Uint16Array => entry instanceof Uint16Array),
		matrices: arrayOf((entry): entry is Uint16Array => entry instanceof Uint16Array),
	})
	const f32 = recordOf({
		past: isNonNegativeInteger,
		format: literalOf(['F32']),
		windows: arrayOf(isFloat32Array),
		matrices: arrayOf(isFloat32Array),
	})
	const q8 = recordOf({
		past: isNonNegativeInteger,
		format: literalOf(['Q8_0']),
		windows: arrayOf(
			(entry): entry is Uint8Array<ArrayBuffer> =>
				entry instanceof Uint8Array && entry.buffer instanceof ArrayBuffer,
		),
		matrices: arrayOf(
			(entry): entry is Uint8Array<ArrayBuffer> =>
				entry instanceof Uint8Array && entry.buffer instanceof ArrayBuffer,
		),
	})
	if (!f16(value) && !f32(value) && !q8(value)) return false
	return value.windows.length === value.matrices.length
}

/**
 * Checks whether a value is a verification forward's result record: exactly its `states` and its
 * `logits`, each a list of `Float32Array` rows.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isForwardResult({ states: [new Float32Array(4)], logits: [new Float32Array(9)] }) // true
 * isForwardResult({ states: [], logits: [[0.5]] }) // false
 * ```
 */
export function isForwardResult(value: unknown): value is ForwardResult {
	return recordOf({
		states: arrayOf(isFloat32Array),
		logits: arrayOf(isFloat32Array),
	})(value)
}

/**
 * Checks whether a value is a verification round's result record: a forward result's `states` and
 * `logits`, an optional delta `state`, and optional `selections`, and no other member.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members, `state` and `selections` absent
 * or valid; false otherwise
 *
 * @example
 * ```ts
 * isRoundResult({ states: [], logits: [] }) // true
 * isRoundResult({ states: [], logits: [], state: undefined }) // false
 * ```
 */
export function isRoundResult(value: unknown): value is RoundResult {
	return recordOf(
		{
			states: arrayOf(isFloat32Array),
			logits: arrayOf(isFloat32Array),
			state: isDeltaState,
			selections: arrayOf(isSelectResult),
		},
		['state', 'selections'],
	)(value)
}

/**
 * Checks whether a value is a prefill's result record: exactly its `states`, a list of
 * `Float32Array` rows, and its `logits`, one `Float32Array` over an `ArrayBuffer` of its own.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isPrefillResult({ states: [new Float32Array(4)], logits: new Float32Array(9) }) // true
 * isPrefillResult({ states: [], logits: [new Float32Array(9)] }) // false
 * ```
 */
export function isPrefillResult(value: unknown): value is PrefillResult {
	return recordOf({
		states: arrayOf(isFloat32Array),
		logits: isUnsharedFloat32Array,
	})(value)
}

/**
 * Checks whether a value is a cache copy record: its `rows`, a positive integer, its `keys` and
 * `values`, each a list of `Float32Array` copies, and an optional delta `delta`, and no other
 * member.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members, `delta` absent or a delta state;
 * false otherwise
 *
 * @example
 * ```ts
 * isCacheState({ rows: 2, keys: [new Float32Array(8)], values: [new Float32Array(8)] }) // true
 * isCacheState({ rows: 0, keys: [], values: [] }) // false
 * ```
 */
export function isCacheState(value: unknown): value is CacheState {
	return recordOf(
		{
			rows: isPositiveInteger,
			keys: arrayOf(isFloat32Array),
			values: arrayOf(isFloat32Array),
			delta: isDeltaState,
		},
		['delta'],
	)(value)
}

/**
 * Checks whether a value is a declared LoRA adapter block group, one of the `ADAPTER_GROUPS`
 * members.
 *
 * @param value - The value to inspect
 * @returns True if the value is a declared adapter group; false otherwise
 *
 * @example
 * ```ts
 * isAdapterGroup('delta') // true
 * isAdapterGroup('vision') // false
 * ```
 */
export function isAdapterGroup(value: unknown): value is AdapterGroup {
	return isString(value) && ADAPTER_GROUPS.some((group) => group === value)
}

/**
 * Checks whether a value is a declared LoRA adapter projection slot, one of the `ADAPTER_SLOTS`
 * members.
 *
 * @param value - The value to inspect
 * @returns True if the value is a declared adapter slot; false otherwise
 *
 * @example
 * ```ts
 * isAdapterSlot('qkv') // true
 * isAdapterSlot('norm') // false
 * ```
 */
export function isAdapterSlot(value: unknown): value is AdapterSlot {
	return isString(value) && ADAPTER_SLOTS.some((slot) => slot === value)
}

/**
 * Checks whether a value is a declared LoRA adapter GGUF target stem, one of the `ADAPTER_TARGETS`
 * members.
 *
 * @param value - The value to inspect
 * @returns True if the value is a declared adapter target; false otherwise
 *
 * @example
 * ```ts
 * isAdapterTarget('attn_q') // true
 * isAdapterTarget('token_embd') // false
 * ```
 */
export function isAdapterTarget(value: unknown): value is AdapterTarget {
	return isString(value) && ADAPTER_TARGETS.some((target) => target === value)
}

/**
 * Checks whether a value is a GGUF target stem whose tensor stacks one matrix per expert, one of
 * the `STACKED_TARGETS` members.
 *
 * @param value - The value to inspect
 * @returns True if the value is a stacked expert target; false otherwise
 *
 * @example
 * ```ts
 * isStackedTarget('ffn_gate_exps') // true
 * isStackedTarget('ffn_gate') // false
 * ```
 */
export function isStackedTarget(value: unknown): value is StackedTarget {
	return isString(value) && STACKED_TARGETS.some((target) => target === value)
}

/**
 * Checks whether a value is a valid LoRA adapter pair with consistent target metadata, matching
 * typed array lengths, and finite weight values.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `AdapterPair`; false otherwise
 *
 * @example
 * ```ts
 * isAdapterPair({ name: 'blk.0.attn_q.weight', layer: 0, group: 'attention', slot: 'query', target: 'attn_q', columns: 2, rows: 2, rank: 1, alpha: 2, down: new Float32Array(2), up: new Float32Array(2) }) // true
 * ```
 */
export function isAdapterPair(value: unknown): value is AdapterPair {
	return holds(() => {
		if (
			!isRecord(value) ||
			!Object.prototype.propertyIsEnumerable.call(value, 'down') ||
			!Object.prototype.propertyIsEnumerable.call(value, 'up')
		) {
			return false
		}
		const { down, up, ...rest } = value
		if (
			!isFloat32Array(down) ||
			!isFloat32Array(up) ||
			!recordOf(
				{
					name: isNonEmptyString,
					layer: andOf(isNonNegativeInteger, isSafeInteger),
					group: isAdapterGroup,
					slot: isAdapterSlot,
					target: isAdapterTarget,
					columns: isPositiveInteger,
					rows: isPositiveInteger,
					rank: isPositiveInteger,
					alpha: isPositiveNumber,
					experts: isPositiveInteger,
				},
				['experts'],
			)(rest)
		) {
			return false
		}
		const spec = ADAPTER_TARGET_SPECS[rest.target]
		if (isStackedTarget(rest.target) !== (rest.experts !== undefined)) return false
		const experts = rest.experts ?? 1
		return (
			rest.name === `blk.${rest.layer}.${rest.target}.weight` &&
			rest.group === spec.group &&
			rest.slot === spec.slot &&
			down.length === experts * rest.rank * rest.columns &&
			up.length === experts * rest.rows * rest.rank &&
			down.every(Number.isFinite) &&
			up.every(Number.isFinite)
		)
	})
}

/**
 * Checks whether a value is a valid LoRA adapter configuration record with a SHA-256 digest, a
 * declared decoder family, a positive finite alpha, a non-empty list of distinct pairs, and
 * optional valid base digest and finite scale.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `AdapterOptions` record; false otherwise
 *
 * @example
 * ```ts
 * isAdapterOptions({ digest: 'a'.repeat(64), family: 'llama', alpha: 4, pairs: [] }) // false
 * ```
 */
export function isAdapterOptions(value: unknown): value is AdapterOptions {
	return holds(() => {
		if (
			!recordOf(
				{
					digest: (candidate): candidate is string =>
						isString(candidate) && SHA256_PATTERN.test(candidate),
					family: keyOf(ARCHITECTURE_FAMILIES),
					alpha: isPositiveNumber,
					pairs: arrayOf(isAdapterPair),
					base: (candidate): candidate is string =>
						isString(candidate) && SHA256_PATTERN.test(candidate),
					scale: isFiniteNumber,
					members: arrayOf(
						recordOf({
							digest: (candidate): candidate is string =>
								isString(candidate) && SHA256_PATTERN.test(candidate),
							scale: isPositiveNumber,
						}),
					),
				},
				['base', 'scale', 'members'],
			)(value) ||
			value.pairs.length === 0
		) {
			return false
		}
		if (value.members !== undefined) {
			if (value.members.length === 0) return false
			const memberDigests = new Set(value.members.map((member) => member.digest))
			if (memberDigests.size !== value.members.length) return false
		}
		const keys = new Set(value.pairs.map((pair) => `${pair.layer}:${pair.target}`))
		const names = new Set(value.pairs.map((pair) => pair.name))
		return keys.size === value.pairs.length && names.size === value.pairs.length
	})
}

/**
 * Checks whether a value is a `ScoreResult` carrying a finite loss, a positive scored token count,
 * and a `Float32Array` of `count` finite log-probabilities.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ScoreResult`; false otherwise
 *
 * @example
 * ```ts
 * isScoreResult({ loss: 1.2, count: 2, logprobs: Float32Array.of(-1.1, -1.3) }) // true
 * ```
 */
export function isScoreResult(value: unknown): value is ScoreResult {
	return holds(
		() =>
			recordOf({
				loss: isFiniteNumber,
				count: isPositiveInteger,
				logprobs: isFloat32Array,
			})(value) &&
			value.logprobs.length === value.count &&
			value.logprobs.every(Number.isFinite),
	)
}

/**
 * Checks whether a value is an admitted full-rank section patch storage format, one of the
 * `SECTION_FORMATS` members.
 *
 * @param value - The value to inspect
 * @returns True if the value is a declared section format; false otherwise
 *
 * @example
 * ```ts
 * isSectionFormat('BF16') // true
 * isSectionFormat('Q4_K') // false
 * ```
 */
export function isSectionFormat(value: unknown): value is SectionFormat {
	return isString(value) && SECTION_FORMATS.some((format) => format === value)
}

/**
 * Checks whether a value is a declared full-rank section target stem, one of the `SECTION_TARGETS`
 * members.
 *
 * @param value - The value to inspect
 * @returns True if the value is a declared section target; false otherwise
 *
 * @example
 * ```ts
 * isSectionTarget('ffn_down') // true
 * isSectionTarget('unknown') // false
 * ```
 */
export function isSectionTarget(value: unknown): value is SectionTarget {
	return isString(value) && SECTION_TARGETS.some((target) => target === value)
}

/**
 * Checks whether a value is a valid full-rank `SectionEntry` with a canonical GGUF tensor name,
 * matching layer presence, positive row and column counts, and finite `F32` values.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `SectionEntry`; false otherwise
 *
 * @example
 * ```ts
 * isSectionEntry({ name: 'output_norm.weight', target: 'output_norm', rows: 1, columns: 4, values: new Float32Array(4) }) // true
 * ```
 */
export function isSectionEntry(value: unknown): value is SectionEntry {
	return holds(() => {
		if (
			!recordOf(
				{
					name: isNonEmptyString,
					layer: andOf(isNonNegativeInteger, isSafeInteger),
					target: isSectionTarget,
					rows: isPositiveInteger,
					columns: isPositiveInteger,
					values: isFloat32Array,
					experts: isPositiveInteger,
				},
				['layer', 'experts'],
			)(value)
		) {
			return false
		}
		const suffix = SECTION_TARGET_SUFFIXES[value.target]
		const top =
			value.target === 'token_embd' || value.target === 'output_norm' || value.target === 'output'
		if (isStackedTarget(value.target) !== (value.experts !== undefined)) return false
		const experts = value.experts ?? 1
		const expected = top
			? value.layer === undefined && value.name === suffix
			: value.layer !== undefined && value.name === `blk.${value.layer}.${suffix}`
		return (
			expected &&
			value.values.length === experts * value.rows * value.columns &&
			value.values.every(Number.isFinite)
		)
	})
}

/**
 * Checks whether a value is a valid `MoEBlock` with positive integer `experts` and `active` counts
 * where `active <= experts`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `MoEBlock`; false otherwise
 *
 * @example
 * ```ts
 * isMoEBlock({ experts: 32, active: 8 }) // true
 * ```
 */
export function isMoEBlock(value: unknown): value is MoEBlock {
	return holds(() => {
		if (!isRecord(value) || !Object.hasOwn(value, 'experts') || !Object.hasOwn(value, 'active')) {
			return false
		}
		const { experts, active } = value
		return isPositiveInteger(experts) && isPositiveInteger(active) && active <= experts
	})
}

/**
 * Checks whether a value is a valid `ArchitectureScales` record with positive finite `embedding`,
 * `attention`, `residual`, and `logit` multipliers.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ArchitectureScales`; false otherwise
 *
 * @example
 * ```ts
 * isArchitectureScales({ embedding: 12, attention: 0.015625, residual: 0.22, logit: 6 }) // true
 * ```
 */
export function isArchitectureScales(value: unknown): value is ArchitectureScales {
	return holds(() =>
		recordOf({
			embedding: isPositiveNumber,
			attention: isPositiveNumber,
			residual: isPositiveNumber,
			logit: isPositiveNumber,
		})(value),
	)
}

/**
 * Checks whether a value is a valid `SectionOptions` record with a SHA-256 digest, a declared
 * decoder family, an optional SHA-256 base digest, and a non-empty list of distinct entries.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `SectionOptions` record; false otherwise
 *
 * @example
 * ```ts
 * isSectionOptions({ digest: 'a'.repeat(64), family: 'llama', entries: [] }) // false
 * ```
 */
export function isSectionOptions(value: unknown): value is SectionOptions {
	return holds(() => {
		if (
			!recordOf(
				{
					digest: (candidate): candidate is string =>
						isString(candidate) && SHA256_PATTERN.test(candidate),
					family: keyOf(ARCHITECTURE_FAMILIES),
					base: (candidate): candidate is string =>
						isString(candidate) && SHA256_PATTERN.test(candidate),
					entries: arrayOf(isSectionEntry),
				},
				['base'],
			)(value) ||
			value.entries.length === 0
		) {
			return false
		}
		const keys = new Set(value.entries.map((entry) => `${entry.layer ?? 'top'}:${entry.target}`))
		const names = new Set(value.entries.map((entry) => entry.name))
		return keys.size === value.entries.length && names.size === value.entries.length
	})
}

/**
 * Checks whether a value is a valid `TrainAdapterPlan` record with positive rank and alpha and
 * optional targets, layers, and seed.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `TrainAdapterPlan`; false otherwise
 *
 * @example
 * ```ts
 * isTrainAdapterPlan({ rank: 4, alpha: 8 }) // true
 * ```
 */
export function isTrainAdapterPlan(value: unknown): value is TrainAdapterPlan {
	return holds(() =>
		recordOf(
			{
				rank: isPositiveInteger,
				alpha: isPositiveNumber,
				targets: arrayOf(isAdapterTarget),
				layers: arrayOf(andOf(isNonNegativeInteger, isSafeInteger)),
				seed: andOf(isNonNegativeInteger, isSafeInteger),
			},
			['targets', 'layers', 'seed'],
		)(value),
	)
}

/**
 * Checks whether a value is a valid `TrainSectionPlan` record with optional layers, targets,
 * rotation block count, rotation interval, norm anchor flag, compact format, stochastic rounding
 * flag, and dither seed.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `TrainSectionPlan`; false otherwise
 *
 * @example
 * ```ts
 * isTrainSectionPlan({ blocks: 1, interval: 5, norms: true }) // true
 * ```
 */
export function isTrainSectionPlan(value: unknown): value is TrainSectionPlan {
	return holds(() =>
		recordOf(
			{
				layers: arrayOf(andOf(isNonNegativeInteger, isSafeInteger)),
				targets: arrayOf(isSectionTarget),
				blocks: isPositiveInteger,
				interval: isPositiveInteger,
				norms: isBoolean,
				format: isSectionFormat,
				stochastic: isBoolean,
				seed: isSeed,
			},
			['layers', 'targets', 'blocks', 'interval', 'norms', 'format', 'stochastic', 'seed'],
		)(value),
	)
}

/**
 * Checks whether a value is a valid `CompactDither` record with safe integer seed, step, and
 * tensor ordinal and an optional non-negative safe integer offset.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `CompactDither`; false otherwise
 *
 * @example
 * ```ts
 * isCompactDither({ seed: 7, step: 10, tensor: 3 }) // true
 * isCompactDither({ seed: 7, step: 10, tensor: 3, offset: -1 }) // false
 * ```
 */
export function isCompactDither(value: unknown): value is CompactDither {
	return holds(() =>
		recordOf(
			{
				seed: isSafeInteger,
				step: isSafeInteger,
				tensor: isSafeInteger,
				offset: andOf(isNonNegativeInteger, isSafeInteger),
			},
			['offset'],
		)(value),
	)
}

/**
 * Checks whether a value is a valid `TrainPlan` record for adapter or full-rank section training.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `TrainPlan`; false otherwise
 *
 * @example
 * ```ts
 * isTrainPlan({ mode: 'adapter', adapter: { rank: 4, alpha: 8 } }) // true
 * ```
 */
export function isTrainPlan(value: unknown): value is TrainPlan {
	return holds(() =>
		recordOf(
			{
				mode: literalOf('adapter', 'section'),
				segment: isPositiveInteger,
				adapter: isTrainAdapterPlan,
				section: isTrainSectionPlan,
			},
			['segment', 'adapter', 'section'],
		)(value),
	)
}

/**
 * Checks whether a value is a valid `TokenSpan` record carrying token ids, a positive prompt length,
 * an optional non-zero finite loss scale, and optional non-negative finite `weights` with a positive
 * sum.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `TokenSpan`; false otherwise
 *
 * @example
 * ```ts
 * isTokenSpan({ tokens: Uint32Array.of(1, 2, 3), prompt: 1 }) // true
 * ```
 */
export function isTokenSpan(value: unknown): value is TokenSpan {
	return holds(() => {
		if (
			!recordOf(
				{
					tokens: isUint32Array,
					prompt: isPositiveInteger,
					scale: (candidate): candidate is number => isFiniteNumber(candidate) && candidate !== 0,
					detailed: isBoolean,
					weights: isFloat32Array,
				},
				['scale', 'detailed', 'weights'],
			)(value)
		) {
			return false
		}
		if (value.weights === undefined) return true
		const count = value.tokens.length - value.prompt
		if (count <= 0 || value.weights.length !== count) return false
		let sum = 0
		for (let i = 0; i < count; i += 1) {
			const weight = value.weights[i]
			if (weight === undefined || !Number.isFinite(weight) || weight < 0) return false
			sum += weight
		}
		return Number.isFinite(sum) && sum > 0
	})
}

/**
 * Checks whether a value is a valid `StepReading` record carrying a finite loss, positive scored
 * token count, and optional per-token cross-entropy losses matching `count`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `StepReading`; false otherwise
 *
 * @example
 * ```ts
 * isStepReading({ loss: 1.5, count: 4 }) // true
 * ```
 */
export function isStepReading(value: unknown): value is StepReading {
	return holds(() => {
		if (
			!recordOf(
				{
					loss: isFiniteNumber,
					count: isPositiveInteger,
					losses: isFloat32Array,
				},
				['losses'],
			)(value)
		) {
			return false
		}
		return (
			value.losses === undefined ||
			(value.losses.length === value.count &&
				value.losses.every((entry) => isFiniteNumber(entry) && entry >= 0))
		)
	})
}

/**
 * Checks whether a value is a valid `ParameterScale` record carrying optional non-negative finite
 * rate and decay multipliers.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ParameterScale`; false otherwise
 *
 * @example
 * ```ts
 * isParameterScale({ rate: 2, decay: 0 }) // true
 * ```
 */
export function isParameterScale(value: unknown): value is ParameterScale {
	return holds(() => {
		if (
			!recordOf(
				{
					rate: isFiniteNumber,
					decay: isFiniteNumber,
				},
				['rate', 'decay'],
			)(value)
		) {
			return false
		}
		return (
			(value.rate === undefined || value.rate >= 0) &&
			(value.decay === undefined || value.decay >= 0)
		)
	})
}

/**
 * Checks whether a value is a valid `OptimizerStep` record carrying AdamW hyperparameters and
 * gradient clipping controls.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `OptimizerStep`; false otherwise
 *
 * @example
 * ```ts
 * isOptimizerStep({ step: 1, rate: 1e-4, decay: 0.01, first: 0.9, second: 0.999, epsilon: 1e-8, clip: 1 }) // true
 * ```
 */
export function isOptimizerStep(value: unknown): value is OptimizerStep {
	return holds(() => {
		if (
			!recordOf(
				{
					step: isPositiveInteger,
					rate: isFiniteNumber,
					decay: isFiniteNumber,
					first: isFiniteNumber,
					second: isFiniteNumber,
					epsilon: isPositiveNumber,
					clip: isFiniteNumber,
					scale: isPositiveNumber,
					parameters: isRecord,
					cautious: isBoolean,
					compensated: isBoolean,
				},
				['scale', 'parameters', 'cautious', 'compensated'],
			)(value)
		) {
			return false
		}
		const parameters = value.parameters
		if (parameters === undefined) {
			return true
		}
		const entries = Object.entries(parameters)
		return entries.every(([key, entry]) => isNonEmptyString(key) && isParameterScale(entry))
	})
}

/**
 * Checks whether a value is a valid `ParameterState` record carrying a parameter name, positive
 * shape dimensions, finite `F32` values, matching or empty `F32` optimizer moment buffers, and an
 * optional matching or empty `F32` Knuth TwoSum compensation buffer.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ParameterState`; false otherwise
 *
 * @example
 * ```ts
 * isParameterState({ name: 'output_norm.weight', shape: [2], values: new Float32Array(2), first: new Float32Array(2), second: new Float32Array(2) }) // true
 * ```
 */
export function isParameterState(value: unknown): value is ParameterState {
	return holds(() => {
		if (
			!recordOf(
				{
					name: isNonEmptyString,
					shape: arrayOf(isPositiveInteger),
					values: isFloat32Array,
					first: isFloat32Array,
					second: isFloat32Array,
					compensation: isFloat32Array,
				},
				['compensation'],
			)(value)
		) {
			return false
		}
		const size = value.shape.reduce((product, extent) => product * extent, 1)
		const momentsOk =
			(value.first.length === size && value.second.length === size) ||
			(value.first.length === 0 && value.second.length === 0)
		const compensationOk =
			value.compensation === undefined ||
			(value.first.length === size &&
				value.compensation.length === size &&
				value.compensation.every(Number.isFinite)) ||
			(value.first.length === 0 && value.compensation.length === 0)
		return (
			value.shape.length > 0 &&
			value.values.length === size &&
			momentsOk &&
			compensationOk &&
			value.values.every(Number.isFinite) &&
			value.first.every(Number.isFinite) &&
			value.second.every(Number.isFinite)
		)
	})
}

/**
 * Checks whether a value is a valid `ParameterReading` record carrying a parameter name, positive
 * shape dimensions, non-negative diagnostic metrics (`NaN` and `+Infinity` allowed to report
 * poisoned tensors), and an optional `[0, 1]` sign `alignment`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ParameterReading`; false otherwise
 *
 * @example
 * ```ts
 * isParameterReading({ name: 'output_norm.weight', shape: [2], gradient: 0.1, peak: 0.05, weight: 1.4, update: 0.002, alignment: 0.5 }) // true
 * ```
 */
export function isParameterReading(value: unknown): value is ParameterReading {
	return holds(
		() =>
			recordOf(
				{
					name: isNonEmptyString,
					shape: arrayOf(isPositiveInteger),
					gradient: (candidate): candidate is number => isNumber(candidate) && !(candidate < 0),
					peak: (candidate): candidate is number => isNumber(candidate) && !(candidate < 0),
					weight: (candidate): candidate is number => isNumber(candidate) && !(candidate < 0),
					update: (candidate): candidate is number => isNumber(candidate) && !(candidate < 0),
					alignment: (candidate): candidate is number =>
						isNumber(candidate) && !(candidate < 0) && !(candidate > 1),
				},
				['alignment'],
			)(value) && value.shape.length > 0,
	)
}

/**
 * Checks whether a value is a compiled `SchemaGrammar` with a valid root index and non-empty node
 * table.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `SchemaGrammar`; false otherwise
 *
 * @example
 * ```ts
 * isSchemaGrammar({ root: 0, nodes: [{ form: 'boolean' }] }) // true
 * isSchemaGrammar({ root: 1, nodes: [] }) // false
 * ```
 */
export function isSchemaGrammar(value: unknown): value is SchemaGrammar {
	return holds(() => {
		if (
			!recordOf({
				root: andOf(isNonNegativeInteger, isSafeInteger),
				nodes: arrayOf(isRecord),
			})(value)
		) {
			return false
		}
		if (value.nodes.length === 0 || value.root >= value.nodes.length) return false
		return value.nodes.every(
			(node) =>
				isNonEmptyString(node['form']) &&
				(node['refused'] === undefined || arrayOf(isString)(node['refused'])) &&
				(node['unique'] === undefined || isBoolean(node['unique'])) &&
				(node['prefix'] === undefined ||
					(arrayOf(andOf(isNonNegativeInteger, isSafeInteger))(node['prefix']) &&
						node['prefix'].every((index) => index < value.nodes.length))),
		)
	})
}

/**
 * Checks whether a value is a `MaskState` carrying a string cache key, an acceptance boolean, and
 * an unconstrained fast-path boolean.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `MaskState`; false otherwise
 *
 * @example
 * ```ts
 * isMaskState({ key: 'done', accepted: true, free: false }) // true
 * isMaskState({ key: '', accepted: 'yes', free: false }) // false
 * ```
 */
export function isMaskState(value: unknown): value is MaskState {
	return holds(() =>
		recordOf({
			key: isString,
			accepted: isBoolean,
			free: isBoolean,
		})(value),
	)
}

/**
 * Checks whether a value is a `SchemaMaskState` carrying `MaskState` fields and canonical pushdown
 * threads.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `SchemaMaskState`; false otherwise
 *
 * @example
 * ```ts
 * isSchemaMaskState({ key: 'done', accepted: true, free: false, threads: [] }) // true
 * isSchemaMaskState({ key: '', accepted: 'yes', free: false, threads: [] }) // false
 * ```
 */
export function isSchemaMaskState(value: unknown): value is SchemaMaskState {
	return holds(() =>
		recordOf({
			key: isString,
			accepted: isBoolean,
			free: isBoolean,
			threads: arrayOf(
				recordOf({
					key: isString,
					frames: arrayOf(isRecord),
				}),
			),
		})(value),
	)
}

/**
 * Checks whether a value is a `ProseMaskState` carrying `MaskState` fields and bounded prose state.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ProseMaskState`; false otherwise
 *
 * @example
 * ```ts
 * isProseMaskState({ key: 'owed:0:0', accepted: false, free: false, phase: 'owed', depth: 0, quoted: false, tail: '' }) // true
 * ```
 */
export function isProseMaskState(value: unknown): value is ProseMaskState {
	return holds(() => {
		if (!isRecord(value)) return false
		for (const name of Object.keys(value)) {
			if (
				name !== 'key' &&
				name !== 'accepted' &&
				name !== 'free' &&
				name !== 'phase' &&
				name !== 'depth' &&
				name !== 'quoted' &&
				name !== 'tail' &&
				name !== 'string' &&
				name !== 'held' &&
				name !== 'carry'
			) {
				return false
			}
		}
		const phase = value['phase']
		const depth = value['depth']
		const quoted = value['quoted']
		const accepted = value['accepted']
		const free = value['free']
		const tail = value['tail']
		const key = value['key']
		if (
			!isString(key) ||
			!isBoolean(accepted) ||
			free !== false ||
			!isString(tail) ||
			(phase !== 'owed' &&
				phase !== 'owed1' &&
				phase !== 'owed2' &&
				phase !== 'open' &&
				phase !== 'brace' &&
				phase !== 'tick1' &&
				phase !== 'tick2' &&
				phase !== 'spent') ||
			!isNonNegativeInteger(depth) ||
			!isSafeInteger(depth) ||
			!isBoolean(quoted)
		) {
			return false
		}
		const strVal = value['string']
		if (strVal !== undefined && !isBoolean(strVal)) return false
		const heldVal = value['held']
		if (heldVal !== undefined && (!isNonNegativeInteger(heldVal) || !isSafeInteger(heldVal))) {
			return false
		}
		const carryVal = value['carry']
		if (
			carryVal !== undefined &&
			(!isArray(carryVal) ||
				carryVal.length > 3 ||
				!carryVal.every((b) => isNonNegativeInteger(b) && isSafeInteger(b) && b <= 255))
		) {
			return false
		}
		const inString = strVal === true
		const heldCount = typeof heldVal === 'number' ? heldVal : 0
		const carryCount = isArray(carryVal) ? carryVal.length : 0
		if (phase === 'owed' || phase === 'owed1' || phase === 'owed2') {
			if (
				accepted ||
				depth !== 0 ||
				quoted ||
				tail !== '' ||
				inString ||
				heldCount !== 0 ||
				carryCount !== 0
			) {
				return false
			}
			return key === `${phase}:0:0`
		}
		if (phase === 'spent') {
			if (
				!accepted ||
				depth !== 0 ||
				quoted ||
				tail !== '' ||
				inString ||
				heldCount !== 0 ||
				carryCount !== 0
			) {
				return false
			}
			return key === 'spent:0:0'
		}
		if (!accepted) return false
		if (phase === 'brace' && (depth < 1 || quoted)) return false
		if ((phase === 'tick1' || phase === 'tick2') && quoted) return false
		if (depth === 0 && (inString || heldCount !== 0)) return false
		if (!inString && heldCount !== 0) return false
		const baseKey = `${phase}:${depth}:${quoted ? '1' : '0'}`
		const fullKey = `${baseKey}:${inString ? '1' : '0'}:${heldCount}:${isArray(carryVal) ? carryVal.join(',') : ''}`
		return key === baseKey || key === fullKey
	})
}

/**
 * Checks whether a value implements `MaskInterface` (`clear`, `mask`, `advance`, and optional `force`).
 *
 * @param value - The value to inspect
 * @returns True if `value` exposes the `MaskInterface` methods; false otherwise
 *
 * @example
 * ```ts
 * isMaskInterface({ clear: () => ({ key: '0', accepted: false, free: true }), mask: () => undefined, advance: (s) => s }) // true
 * ```
 */
export function isMaskInterface(value: unknown): value is MaskInterface {
	return holds(() => {
		if (
			!isObject(value) ||
			!isFunction(Reflect.get(value, 'clear')) ||
			!isFunction(Reflect.get(value, 'mask')) ||
			!isFunction(Reflect.get(value, 'advance'))
		) {
			return false
		}
		const force = Reflect.get(value, 'force')
		const bitset = Reflect.get(value, 'bitset')
		return (
			(force === undefined || isFunction(force)) && (bitset === undefined || isFunction(bitset))
		)
	})
}

/**
 * Checks whether a value is a `SpanMaskState` carrying `MaskState` fields, a `free`, `concluding`, or
 * `inner` phase discriminant, token counters, and an inner `MaskState` when in the `inner` phase.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `SpanMaskState`; false otherwise
 *
 * @example
 * ```ts
 * isSpanMaskState({ key: 'free:0:0:1', accepted: false, free: true, phase: 'free', count: 0, matched: 0 }) // true
 * isSpanMaskState({ key: 'free:0:0:1', accepted: false, free: true, phase: 'free', count: -1, matched: 0 }) // false
 * ```
 */
export function isSpanMaskState(value: unknown): value is SpanMaskState {
	return holds(() =>
		unionOf(
			recordOf({
				key: isString,
				accepted: isBoolean,
				free: isBoolean,
				phase: literalOf(['free']),
				count: andOf(isNonNegativeInteger, isSafeInteger),
				matched: andOf(isNonNegativeInteger, isSafeInteger),
			}),
			recordOf({
				key: isString,
				accepted: isBoolean,
				free: isBoolean,
				phase: literalOf(['concluding']),
				count: andOf(isNonNegativeInteger, isSafeInteger),
				position: andOf(isNonNegativeInteger, isSafeInteger),
			}),
			recordOf({
				key: isString,
				accepted: isBoolean,
				free: isBoolean,
				phase: literalOf(['inner']),
				count: andOf(isNonNegativeInteger, isSafeInteger),
				matched: andOf(isNonNegativeInteger, isSafeInteger),
				inner: objectOf({ key: isString, accepted: isBoolean, free: isBoolean }),
			}),
		)(value),
	)
}

/**
 * Checks whether a value is a `Uint32Array` backed by an ordinary `ArrayBuffer`, never a shared
 * buffer.
 *
 * @param value - The value to inspect
 * @returns True if `value` is a `Uint32Array` backed by an `ArrayBuffer`; false otherwise
 *
 * @example
 * ```ts
 * isUnsharedUint32Array(Uint32Array.of(1, 2)) // true
 * ```
 */
export function isUnsharedUint32Array(value: unknown): value is Uint32Array<ArrayBuffer> {
	return isUint32Array(value) && isArrayBuffer(value.buffer)
}

/**
 * Checks whether a value is a `SelectResult` carrying equal-length unshared `ids` and `logits`
 * typed arrays.
 *
 * @param value - The value to inspect
 * @returns True if `value` is a valid `SelectResult`; false otherwise
 *
 * @example
 * ```ts
 * isSelectResult({ ids: Uint32Array.of(1), logits: Float32Array.of(2) }) // true
 * ```
 */
export function isSelectResult(value: unknown): value is SelectResult {
	return holds(() => {
		if (
			!recordOf({
				ids: isUnsharedUint32Array,
				logits: isUnsharedFloat32Array,
			})(value)
		) {
			return false
		}
		return value.ids.length > 0 && value.ids.length === value.logits.length
	})
}

/**
 * Checks whether a value is a multi-step greedy advance result record: non-empty `ids` and `logits`
 * arrays of equal length over owned `ArrayBuffer`s, an optional delta `state`, and no other member.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `AdvanceResult`; false otherwise
 *
 * @example
 * ```ts
 * isAdvanceResult({ ids: Uint32Array.of(1), logits: Float32Array.of(2) }) // true
 * isAdvanceResult({ ids: Uint32Array.of(1), logits: Float32Array.of(2), state: undefined }) // false
 * ```
 */
export function isAdvanceResult(value: unknown): value is AdvanceResult {
	return holds(() => {
		if (
			!recordOf(
				{
					ids: isUnsharedUint32Array,
					logits: isUnsharedFloat32Array,
					state: isDeltaState,
				},
				['state'],
			)(value)
		) {
			return false
		}
		return value.ids.length > 0 && value.ids.length === value.logits.length
	})
}

/**
 * Checks whether a forward seam exposes a `select` method for device-side top-k selection.
 *
 * @param forward - The forward seam to inspect
 * @returns True if `forward` implements `SelectForwardInterface`; false otherwise
 *
 * @example
 * ```ts
 * isSelectForward(forward) // true on GraphicsForward and WorkerForward
 * ```
 */
export function isSelectForward(forward: ForwardInterface): forward is SelectForwardInterface {
	return 'select' in forward && isFunction(forward.select)
}

/**
 * Checks whether a value is one of the admitted paged attention KV cache formats (`F32`, `F16`, or
 * `Q8_0`).
 *
 * @param value - The value to inspect
 * @returns True if the value is a member of `CACHE_FORMATS`; false otherwise
 *
 * @example
 * ```ts
 * isCacheFormat('Q8_0') // true
 * isCacheFormat('BF16') // false
 * ```
 */
export function isCacheFormat(value: unknown): value is CacheFormat {
	return holds(() => literalOf(CACHE_FORMATS)(value))
}

/**
 * Checks whether a value is a physical paged attention KV block holding a non-negative integer id,
 * a valid cache format, positive block and stride counts, and an `ArrayBuffer` payload.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `BatchPage`; false otherwise
 *
 * @example
 * ```ts
 * isBatchPage({ id: 0, format: 'F32', block: 16, buffer: new ArrayBuffer(64), stride: 4 }) // true
 * isBatchPage({ id: -1, format: 'F32', block: 16, buffer: new ArrayBuffer(64), stride: 4 }) // false
 * ```
 */
export function isBatchPage(value: unknown): value is BatchPage {
	return holds(() =>
		recordOf({
			id: andOf(isNonNegativeInteger, isSafeInteger),
			format: isCacheFormat,
			block: isPositiveInteger,
			buffer: isArrayBuffer,
			stride: isPositiveInteger,
		})(value),
	)
}

/**
 * Checks whether a value is a `BatchStats` telemetry snapshot carrying non-negative queue, slot,
 * page, cache, epoch, and byte counts.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `BatchStats`; false otherwise
 *
 * @example
 * ```ts
 * isBatchStats({ queued: 0, active: 0, slots: 8, pages: 0, capacity: 16, hits: 0, misses: 0, prefixes: 0, epoch: 0, bytes: 0 }) // true
 * ```
 */
export function isBatchStats(value: unknown): value is BatchStats {
	return holds(() =>
		recordOf({
			queued: andOf(isNonNegativeInteger, isSafeInteger),
			active: andOf(isNonNegativeInteger, isSafeInteger),
			slots: isPositiveInteger,
			pages: andOf(isNonNegativeInteger, isSafeInteger),
			capacity: isPositiveInteger,
			hits: andOf(isNonNegativeInteger, isSafeInteger),
			misses: andOf(isNonNegativeInteger, isSafeInteger),
			prefixes: andOf(isNonNegativeInteger, isSafeInteger),
			epoch: andOf(isNonNegativeInteger, isSafeInteger),
			bytes: andOf(isNonNegativeInteger, isSafeInteger),
		})(value),
	)
}

/**
 * Checks whether a value is a weight bank window record: exactly a non-negative safe integer
 * `start` and a safe integer `end` strictly greater than `start`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `PassBank`; false otherwise
 *
 * @example
 * ```ts
 * isPassBank({ start: 1_048_576, end: 2_097_152 }) // true
 * isPassBank({ start: 2_097_152, end: 1_048_576 }) // false
 * ```
 */
export function isPassBank(value: unknown): value is PassBank {
	return holds(() => {
		if (
			!recordOf({
				start: andOf(isNonNegativeInteger, isSafeInteger),
				end: andOf(isNonNegativeInteger, isSafeInteger),
			})(value)
		) {
			return false
		}
		return value.end > value.start
	})
}

/**
 * Checks whether a value is a valid half-open UTF-16 `TextRange`: a record carrying non-negative
 * safe integer `start` and `end` offsets with `start <= end`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `TextRange`; false otherwise
 *
 * @example
 * ```ts
 * isTextRange({ start: 0, end: 5 }) // true
 * isTextRange({ start: 5, end: 2 }) // false
 * ```
 */
export function isTextRange(value: unknown): value is TextRange {
	return holds(() => {
		if (
			!recordOf({
				start: andOf(isNonNegativeInteger, isSafeInteger),
				end: andOf(isNonNegativeInteger, isSafeInteger),
			})(value)
		) {
			return false
		}
		return value.start <= value.end
	})
}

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
 * attention or a delta block's layout, its `norm`, its `length`, and an optional `output` matrix.
 *
 * @remarks
 * An attention block's layout holds exactly its `mixer`, `'attention'`, its `attention`,
 * `projection`, optional `query` and `key`, `output`, `feedforward`, `gate`, `down`, and optional
 * `experts`; a delta block's holds exactly its `mixer`, `'delta'`, its `delta`, `projection`,
 * `taps`, `bias`, `decay`, `norm`, `output`, `feedforward`, `gate`, `down`, and optional
 * `experts`. Each matrix passes `isMatrixLayout`, and every other member is a number.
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
	const isStackedMatrixLayout = recordOf({
		offset: isNumber,
		format: (format: unknown): format is WeightFormat =>
			isString(format) && format !== 'F16' && Object.hasOwn(GGUF_FORMATS, format),
		rows: isNumber,
		experts: isNumber,
		stride: isNumber,
	})
	const isExpertFeedLayout = recordOf({
		router: isMatrixLayout,
		gate: isStackedMatrixLayout,
		up: isStackedMatrixLayout,
		down: isStackedMatrixLayout,
	})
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
							experts: isExpertFeedLayout,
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
							experts: isExpertFeedLayout,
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
 * `strict` mode, its `architecture`, its `limit`, and its optional `offset`.
 *
 * @remarks
 * `memory` is a `WebAssembly.Memory` and `module` a `WebAssembly.Module`. The architecture holds
 * exactly its `family`, an `ARCHITECTURE_FAMILIES` key, its `dimension`, `layers`, `queries`,
 * `groups`, `head`, `rotary`, `width`, `vocabulary`, `theta`, and `epsilon`, each a number, an
 * optional `delta` of exactly its `interval`, `keys`, `values`, `head`, and `taps`, each a number,
 * optional `sections`, a list of numbers, an optional `moe` block passing `isMoEBlock`, and
 * optional `scales` passing `isArchitectureScales`.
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
					family: keyOf(ARCHITECTURE_FAMILIES),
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
					moe: isMoEBlock,
					scales: isArchitectureScales,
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
		unionOf(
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
 * Checks whether a value is a failure a forward worker reports: exactly its `code`, an
 * `INFER_ERROR_CODES` member, its `message`, a string, and an optional `context` record.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isForwardFault({ code: 'HOST', message: 'No WebGPU.' }) // true
 * isForwardFault({ code: 'LOST', message: 'gone' }) // false
 * ```
 */
export function isForwardFault(value: unknown): value is ForwardFault {
	return recordOf({ code: literalOf(INFER_ERROR_CODES), message: isString, context: isRecord }, [
		'context',
	])(value)
}

/**
 * Checks whether a value is a forward worker's setup: its `context`, its `weights`, and the
 * optional members a rung reads.
 *
 * @remarks
 * `context` is an executor context whose `memory` is optional, as `isExecutorContext` reads the
 * rest of it, and `weights` passes `isWeightLayout`. Where `memory` is absent, `bytes` must carry
 * the weights: a `Uint8Array` over an `ArrayBuffer`, with an optional non-negative integer
 * `offset`. `runtime` is a `FORWARD_RUNTIMES` member, `host` holds at most its `size` and
 * `timeout`, `adapter` passes `isAdapterOptions`, `patch` passes `isSectionOptions`, and `stop` is
 * a `SharedArrayBuffer` of at least one 32-bit slot. `request`, `limits`, and `features` are
 * records, `chunk` and `taper` positive integers, and `languages` a list of strings.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of those members; false otherwise
 *
 * @example
 * ```ts
 * isForwardSetup({ context, weights, host: { size: 8 }, stop: new SharedArrayBuffer(4) }) // true
 * isForwardSetup({ context: { ...context, memory: undefined }, weights }) // false
 * ```
 */
export function isForwardSetup(value: unknown): value is ForwardSetup {
	return holds(() => {
		if (
			!recordOf(
				{
					context: isRecord,
					weights: isWeightLayout,
					bytes: (bytes: unknown): bytes is Uint8Array<ArrayBuffer> =>
						isUint8Array(bytes) && isArrayBuffer(bytes.buffer),
					offset: isNonNegativeInteger,
					runtime: literalOf(FORWARD_RUNTIMES),
					host: recordOf({ size: isNumber, timeout: isNumber }, true),
					adapter: isAdapterOptions,
					patch: isSectionOptions,
					stop: isSharedArrayBuffer,
					request: isRecord,
					limits: isRecord,
					chunk: isPositiveInteger,
					taper: isPositiveInteger,
					cap: isPositiveInteger,
					cache: isCacheFormat,
					adapters: isPositiveInteger,
					budget: isPositiveInteger,
					bindings: isPositiveInteger,
					features: isRecord,
					languages: arrayOf(isString),
				},
				[
					'bytes',
					'offset',
					'runtime',
					'host',
					'adapter',
					'patch',
					'stop',
					'request',
					'limits',
					'chunk',
					'taper',
					'cap',
					'cache',
					'adapters',
					'budget',
					'bindings',
					'features',
					'languages',
				],
			)(value)
		) {
			return false
		}
		const { context, bytes, stop } = value
		const memory = context['memory']
		if (stop !== undefined && stop.byteLength < Int32Array.BYTES_PER_ELEMENT) return false
		if (memory !== undefined) return isExecutorContext(context)
		const placeholder = new WebAssembly.Memory({ initial: 0, maximum: 0 })
		return bytes !== undefined && isExecutorContext({ ...context, memory: placeholder })
	})
}

/**
 * Checks whether a value is a port forward's request: exactly its `id`, a positive integer, its
 * `command`, a `ForwardCommand`, an optional `target`, and an optional `input`.
 *
 * @remarks
 * An `abort` request names the id of the request it stops in `target`, a positive integer. The
 * worker reads each command's `input` against that command's own shape when it runs it.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isForwardRequest({ id: 1, command: 'predict', input: { sequence: [263, 0, 5], past: 0 } }) // true
 * isForwardRequest({ id: 2, command: 'abort' }) // false
 * ```
 */
export function isForwardRequest(value: unknown): value is ForwardRequest {
	return holds(
		() =>
			recordOf(
				{
					id: isPositiveInteger,
					command: literalOf(
						'embed',
						'predict',
						'select',
						'advance',
						'verify',
						'prefill',
						'restore',
						'save',
						'load',
						'shift',
						'adapt',
						'evict',
						'section',
						'score',
						'prefixes',
						'batch',
						'abort',
						'destroy',
					),
					target: isPositiveInteger,
					input: (input: unknown): input is unknown => input !== undefined,
				},
				['target', 'input'],
			)(value) &&
			(value.command !== 'abort' || value.target !== undefined),
	)
}

/**
 * Checks whether a value is a `BaseImportSource` (`{ layout: 'single', weights }` or
 * `{ layout: 'sharded', index, shards }`) whose byte sources satisfy `isByteSource`.
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `BaseImportSource`; false otherwise
 *
 * @example
 * ```ts
 * isBaseImportSource(null) // false
 * ```
 */
export function isBaseImportSource(value: unknown): value is BaseImportSource {
	return holds(() => {
		if (!isRecord(value)) return false
		if (value.layout === 'single') return isByteSource(value.weights)
		if (value.layout === 'sharded') {
			return (
				isString(value.index) &&
				isMap(value.shards) &&
				value.shards.size > 0 &&
				Array.from(value.shards.entries()).every(
					([key, source]) => isNonEmptyString(key) && isByteSource(source),
				)
			)
		}
		return false
	})
}

/**
 * Checks whether a value is a named GGUF quantization recipe (`'Q8_0'` or `'Q4_K_M'`).
 *
 * @param value - The value to inspect
 * @returns True if the value is a member of `QUANTIZATION_RECIPES`; false otherwise
 *
 * @example
 * ```ts
 * isQuantizationRecipe('Q4_K_M') // true
 * ```
 */
export function isQuantizationRecipe(value: unknown): value is QuantizationRecipe {
	return isString(value) && Object.hasOwn(QUANTIZATION_RECIPES, value)
}

/**
 * Checks whether a value is a quantized GGUF tensor format emitted by the quantizer.
 *
 * @param value - The value to inspect
 * @returns True if the value is one of `QUANTIZATION_FORMATS`; false otherwise
 *
 * @example
 * ```ts
 * isQuantizationFormat('Q6_K') // true
 * ```
 */
export function isQuantizationFormat(value: unknown): value is QuantizationFormat {
	return isString(value) && QUANTIZATION_FORMATS.some((entry) => entry === value)
}

/**
 * Checks whether a value satisfies the `BaseQuantizeInput` structure (`{ source, recipe, chunk?,
 * progress?, signal? }`) with total untrusted-Proxy safety.
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `BaseQuantizeInput`; false otherwise
 *
 * @example
 * ```ts
 * isBaseQuantizeInput(null) // false
 * ```
 */
export function isBaseQuantizeInput(value: unknown): value is BaseQuantizeInput {
	return holds(() =>
		recordOf(
			{
				source: isByteSource,
				recipe: isQuantizationRecipe,
				chunk: (chunk: unknown): chunk is number =>
					isPositiveInteger(chunk) && isSafeInteger(chunk),
				progress: (progress: unknown): progress is NonNullable<BaseQuantizeInput['progress']> =>
					isFunction(progress),
				signal: isTimeoutSignal,
			},
			['chunk', 'progress', 'signal'],
		)(value),
	)
}

/**
 * Checks whether a value is a compact packed `Q8_0` or `F16` KV cache wire carrier whose byte
 * lengths match its declared shape.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `PackedCacheWire`; false otherwise
 *
 * @example
 * ```ts
 * isPackedCacheWire(null) // false
 * ```
 */
export function isPackedCacheWire(value: unknown): value is PackedCacheWire {
	return holds(() => {
		if (!isRecord(value) || value.packed !== true) return false
		const { layout, format, rows, layers, span, stride, delta } = value
		if (
			!isCacheFormat(format) ||
			format === 'F32' ||
			!isPositiveInteger(rows) ||
			!isPositiveInteger(layers) ||
			!isPositiveInteger(span) ||
			!isPositiveInteger(stride) ||
			(delta !== undefined && !isDeltaState(delta))
		) {
			return false
		}
		const minStride = format === 'F16' ? span * 2 : Math.ceil(span / 32) * 2 + span
		if (!isSafeInteger(minStride) || stride < minStride) return false
		const expectedBytes = layers * 2 * rows * stride
		if (!isSafeInteger(expectedBytes)) return false
		if (layout === 'contiguous') {
			return (
				recordOf(
					{
						packed: literalOf(true),
						layout: literalOf('contiguous'),
						format: isCacheFormat,
						rows: isPositiveInteger,
						layers: isPositiveInteger,
						span: isPositiveInteger,
						stride: isPositiveInteger,
						buffer: isArrayBuffer,
						delta: isDeltaState,
					},
					['delta'],
				)(value) &&
				!value.buffer.detached &&
				value.buffer.byteLength === expectedBytes
			)
		}
		if (layout === 'pages') {
			return (
				recordOf(
					{
						packed: literalOf(true),
						layout: literalOf('pages'),
						format: isCacheFormat,
						rows: isPositiveInteger,
						layers: isPositiveInteger,
						span: isPositiveInteger,
						stride: isPositiveInteger,
						pages: arrayOf(
							(item: unknown): item is Uint8Array<ArrayBuffer> =>
								isUint8Array(item) && isArrayBuffer(item.buffer) && !item.buffer.detached,
						),
						delta: isDeltaState,
					},
					['delta'],
				)(value) &&
				value.pages.length === Math.ceil(rows / BATCH_BLOCK) &&
				value.pages.every(
					(item, index) =>
						item.byteLength ===
						layers * 2 * Math.min(BATCH_BLOCK, rows - index * BATCH_BLOCK) * stride,
				)
			)
		}
		return false
	})
}

/**
 * Checks whether a value is a forward worker's reply: exactly its `id`, a positive integer, its
 * `outcome`, and what that outcome carries.
 *
 * @remarks
 * A `value` reply carries an optional `value`: a `Float32Array` over an `ArrayBuffer` of its own, a
 * selection, a round result, a prefill result, a cache copy, a compact `PackedCacheWire`, a score,
 * or a batch value of its `logits`, `pages`, `deltas`, optional `selections`, and `evictedDeltas`.
 * A `fault` reply carries its `error`, as `isForwardFault` reads it. A `block` or `pass` reply
 * carries nothing more.
 *
 * @param value - The value to inspect
 * @returns True if the value is a record of exactly those members; false otherwise
 *
 * @example
 * ```ts
 * isForwardReply({ id: 1, outcome: 'value', value: new Float32Array(9) }) // true
 * isForwardReply({ id: 1, outcome: 'fault', fault: { code: 'ABORT', message: 'stopped' } }) // false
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
					isSelectResult,
					isAdvanceResult,
					isRoundResult,
					isPrefillResult,
					isCacheState,
					isPackedCacheWire,
					isScoreResult,
					recordOf(
						{
							logits: arrayOf(isUnsharedFloat32Array),
							pages: arrayOf(
								(page: unknown): page is Uint8Array<ArrayBuffer> =>
									isUint8Array(page) && isArrayBuffer(page.buffer),
							),
							deltas: arrayOf(unionOf(isUndefined, isDeltaState)),
							selections: arrayOf(unionOf(isUndefined, isSelectResult)),
							evictedDeltas: arrayOf(isNonNegativeInteger),
						},
						['selections'],
					),
				),
			},
			['value'],
		),
		recordOf({ id: isPositiveInteger, outcome: literalOf('fault'), error: isForwardFault }),
		recordOf({ id: isPositiveInteger, outcome: literalOf('block', 'pass') }),
	)(value)
}

/**
 * Checks whether a value satisfies the structural `CLIPTokenizerInterface` contract: an object
 * carrying a positive integer `vocabulary`, an integer `length` of at least 2, boundary ids `begin`,
 * `end`, and `pad` inside `0..vocabulary - 1`, and `encode` and `decode` functions.
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `CLIPTokenizerInterface`; false otherwise
 *
 * @example
 * ```ts
 * isCLIPTokenizer({
 * 	vocabulary: 3,
 * 	length: 4,
 * 	begin: 0,
 * 	end: 1,
 * 	pad: 1,
 * 	encode: () => [0, 1, 1, 1],
 * 	decode: () => '',
 * }) // true
 * ```
 */
export function isCLIPTokenizer(value: unknown): value is CLIPTokenizerInterface {
	return holds(() => {
		if (!isObject(value)) return false
		const vocabulary: unknown = Reflect.get(value, 'vocabulary')
		const length: unknown = Reflect.get(value, 'length')
		const begin: unknown = Reflect.get(value, 'begin')
		const end: unknown = Reflect.get(value, 'end')
		const pad: unknown = Reflect.get(value, 'pad')
		const encode: unknown = Reflect.get(value, 'encode')
		const decode: unknown = Reflect.get(value, 'decode')
		return (
			isPositiveInteger(vocabulary) &&
			isSafeInteger(length) &&
			length >= 2 &&
			isNonNegativeInteger(begin) &&
			begin < vocabulary &&
			isNonNegativeInteger(end) &&
			end < vocabulary &&
			isNonNegativeInteger(pad) &&
			pad < vocabulary &&
			isFunction(encode) &&
			isFunction(decode)
		)
	})
}

/**
 * Checks whether a value satisfies the structural `DiffuserInterface` contract: an object carrying
 * an `architecture` with `clip`, `unet`, `vae`, and `schedule` objects, a `digest` string, a
 * `strict` boolean, a positive integer `limit`, and `generate` and `destroy` functions.
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `DiffuserInterface`; false otherwise
 *
 * @example
 * ```ts
 * isDiffuser(null) // false
 * ```
 */
export function isDiffuser(value: unknown): value is DiffuserInterface {
	return holds(() => {
		if (!isObject(value)) return false
		const architecture: unknown = Reflect.get(value, 'architecture')
		const digest: unknown = Reflect.get(value, 'digest')
		const strict: unknown = Reflect.get(value, 'strict')
		const limit: unknown = Reflect.get(value, 'limit')
		const generate: unknown = Reflect.get(value, 'generate')
		const encode: unknown = Reflect.get(value, 'encode')
		const decode: unknown = Reflect.get(value, 'decode')
		const destroy: unknown = Reflect.get(value, 'destroy')
		return (
			isObject(architecture) &&
			isObject(Reflect.get(architecture, 'clip')) &&
			isObject(Reflect.get(architecture, 'unet')) &&
			isObject(Reflect.get(architecture, 'vae')) &&
			isObject(Reflect.get(architecture, 'schedule')) &&
			isString(digest) &&
			isBoolean(strict) &&
			isPositiveInteger(limit) &&
			isFunction(generate) &&
			isFunction(encode) &&
			isFunction(decode) &&
			isFunction(destroy)
		)
	})
}

/**
 * Checks whether a value satisfies the structural `ByteSourceInterface` contract: an object
 * carrying a non-negative safe integer `size` and a `read` function.
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `ByteSourceInterface`; false otherwise
 *
 * @example
 * ```ts
 * isByteSource({ size: 4, read: async () => new Uint8Array(4) }) // true
 * isByteSource({ size: -1, read: async () => new Uint8Array(0) }) // false
 * ```
 */
export function isByteSource(value: unknown): value is ByteSourceInterface {
	return holds(() => {
		if (!isObject(value)) return false
		const size: unknown = Reflect.get(value, 'size')
		const read: unknown = Reflect.get(value, 'read')
		return isNonNegativeInteger(size) && isSafeInteger(size) && isFunction(read)
	})
}

/**
 * Checks whether a value is a `DiffuserTokenizerSource` record carrying `vocabulary` and `merges`
 * byte sources and an optional `config` byte source.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `DiffuserTokenizerSource` record; false otherwise
 *
 * @example
 * ```ts
 * isDiffuserTokenizerSource({}) // false
 * ```
 */
export function isDiffuserTokenizerSource(value: unknown): value is DiffuserTokenizerSource {
	return holds(() =>
		recordOf({ vocabulary: isByteSource, merges: isByteSource, config: isByteSource }, ['config'])(
			value,
		),
	)
}

/**
 * Checks whether a value is a `DiffuserSource` record carrying `clip`, `unet`, and `vae` component
 * sources, a `tokenizer` byte source or split `vocabulary` and `merges` source, and an optional
 * `schedule` byte source.
 *
 * @remarks
 * Each byte source is checked through `isByteSource` and a split tokenizer through
 * `isDiffuserTokenizerSource`. A sharded component's `weights` must be a non-empty `Map` from
 * non-empty shard filenames to byte sources.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `DiffuserSource` record; false otherwise
 *
 * @example
 * ```ts
 * isDiffuserSource({}) // false
 * ```
 */
export function isDiffuserSource(value: unknown): value is DiffuserSource {
	const isShardMap = andOf<ReadonlyMap<string, ByteSourceInterface>>(
		mapOf(isNonEmptyString, isByteSource),
		(shards) => shards.size > 0,
	)
	const isComponent = recordOf(
		{
			config: isByteSource,
			weights: unionOf(isByteSource, isShardMap),
			index: isByteSource,
		},
		['index'],
	)
	return holds(() =>
		recordOf(
			{
				clip: isComponent,
				unet: isComponent,
				vae: isComponent,
				tokenizer: unionOf(isByteSource, isDiffuserTokenizerSource),
				schedule: isByteSource,
			},
			['schedule'],
		)(value),
	)
}

/**
 * Checks whether a value is a `DiffuserSchedule` record with a positive finite `scale` and an array
 * of `DiffuserStep` records whose `timestep` is a non-negative safe integer, `input`, `state`, and
 * `output` are finite numbers, and `noise` is a non-negative finite number.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `DiffuserSchedule` record; false otherwise
 *
 * @example
 * ```ts
 * isDiffuserSchedule({
 * 	scale: 1,
 * 	steps: [{ timestep: 999, input: 1, state: 0, output: 1, noise: 0 }],
 * }) // true
 * ```
 */
export function isDiffuserSchedule(value: unknown): value is DiffuserSchedule {
	const isStep = recordOf({
		timestep: andOf(isNonNegativeInteger, isSafeInteger),
		input: isFiniteNumber,
		state: isFiniteNumber,
		output: isFiniteNumber,
		noise: andOf<number>(isFiniteNumber, (noise) => noise >= 0),
	})
	return holds(() =>
		recordOf({
			scale: isPositiveNumber,
			steps: arrayOf((entry): entry is DiffuserStep => isStep(entry)),
		})(value),
	)
}

/**
 * Checks whether a value is a valid `DiffuserLatent` record carrying positive integer `width`,
 * `height`, and `channels` and an unshared single-precision `samples` array of length
 * `width * height * channels` with finite values.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `DiffuserLatent`; false otherwise
 *
 * @example
 * ```ts
 * isDiffuserLatent({ width: 2, height: 2, channels: 4, samples: new Float32Array(16) }) // true
 * ```
 */
export function isDiffuserLatent(value: unknown): value is DiffuserLatent {
	return holds(
		() =>
			recordOf({
				width: isPositiveInteger,
				height: isPositiveInteger,
				channels: isPositiveInteger,
				samples: isUnsharedFloat32Array,
			})(value) &&
			value.samples.length === value.width * value.height * value.channels &&
			value.samples.every(Number.isFinite),
	)
}

/**
 * Checks whether a value is a declared diffusion LoRA component target, one of the
 * `DIFFUSER_ADAPTER_TARGETS` members.
 *
 * @param value - The value to inspect
 * @returns True if the value is a declared diffusion adapter target; false otherwise
 *
 * @example
 * ```ts
 * isDiffuserAdapterTarget('unet') // true
 * isDiffuserAdapterTarget('vae') // false
 * ```
 */
export function isDiffuserAdapterTarget(value: unknown): value is DiffuserAdapterTarget {
	return isString(value) && DIFFUSER_ADAPTER_TARGETS.some((target) => target === value)
}

/**
 * Checks whether a value is a valid diffusion LoRA adapter pair with a declared component target,
 * non-empty tensor name, positive dimensions and rank, positive finite alpha, and finite unshared
 * single-precision `down` and `up` arrays of matching lengths.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `DiffuserAdapterPair`; false otherwise
 *
 * @example
 * ```ts
 * isDiffuserAdapterPair({
 * 	target: 'unet',
 * 	name: 'conv_in.weight',
 * 	rows: 2,
 * 	columns: 2,
 * 	rank: 1,
 * 	alpha: 1,
 * 	down: new Float32Array(2),
 * 	up: new Float32Array(2),
 * }) // true
 * ```
 */
export function isDiffuserAdapterPair(value: unknown): value is DiffuserAdapterPair {
	return holds(() => {
		if (
			!recordOf({
				target: isDiffuserAdapterTarget,
				name: isNonEmptyString,
				rows: isPositiveInteger,
				columns: isPositiveInteger,
				rank: isPositiveInteger,
				alpha: isPositiveNumber,
				down: isUnsharedFloat32Array,
				up: isUnsharedFloat32Array,
			})(value)
		) {
			return false
		}
		return (
			value.down.length === value.rank * value.columns &&
			value.up.length === value.rows * value.rank &&
			value.down.every(Number.isFinite) &&
			value.up.every(Number.isFinite)
		)
	})
}

/**
 * Checks whether a value satisfies the structural `DiffuserAdapterInterface` contract: an object
 * carrying a SHA-256 `digest`, a finite `scale`, a non-empty array of valid `DiffuserAdapterPair`
 * records, and a `scaled` method.
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `DiffuserAdapterInterface`; false otherwise
 *
 * @example
 * ```ts
 * isDiffuserAdapter(null) // false
 * ```
 */
export function isDiffuserAdapter(value: unknown): value is DiffuserAdapterInterface {
	return holds(() => {
		if (!isObject(value)) return false
		const digest: unknown = Reflect.get(value, 'digest')
		const scale: unknown = Reflect.get(value, 'scale')
		const pairs: unknown = Reflect.get(value, 'pairs')
		const scaled: unknown = Reflect.get(value, 'scaled')
		return (
			isString(digest) &&
			SHA256_PATTERN.test(digest) &&
			isFiniteNumber(scale) &&
			arrayOf(isDiffuserAdapterPair)(pairs) &&
			pairs.length > 0 &&
			isFunction(scaled)
		)
	})
}

/**
 * Checks whether a value is a valid {@link ClosureRule}, refusing zero branches, selector/values
 * mismatches, duplicate branch values, undeclared or duplicate scopes, overlapping fields in one
 * branch, empty references, non-positive limits, or invalid ASCII charsets.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid `ClosureRule`; false otherwise
 *
 * @example
 * ```ts
 * isClosureRule({ branches: [{ scopes: [{ name: 'in' }], definitions: [], references: [] }] }) // true
 * ```
 */
export function isClosureRule(value: unknown): value is ClosureRule {
	return holds(() => {
		if (!isRecord(value)) return false
		for (const key of Object.keys(value)) {
			if (key !== 'selector' && key !== 'branches') return false
		}
		const hasSelector = value['selector'] !== undefined
		if (hasSelector) {
			const selector = value['selector']
			if (!isArray(selector) || selector.length === 0) return false
			for (const seg of selector) {
				if (isString(seg)) {
					if (seg.length === 0) return false
				} else if (isNumber(seg)) {
					if (!isNonNegativeInteger(seg) || !isSafeInteger(seg)) return false
				} else if (isArray(seg) && (seg.length === 1 || seg.length === 2)) {
					const from = seg[0]
					const to = seg[1]
					if (!isNonNegativeInteger(from) || !isSafeInteger(from)) return false
					if (to !== undefined && (!isNonNegativeInteger(to) || !isSafeInteger(to) || to < from)) {
						return false
					}
				} else {
					return false
				}
			}
		}
		const branches = value['branches']
		if (!isArray(branches) || branches.length === 0) return false
		const seenValues = new Set<string>()
		for (const branch of branches) {
			if (!isRecord(branch)) return false
			for (const key of Object.keys(branch)) {
				if (key !== 'values' && key !== 'scopes' && key !== 'definitions' && key !== 'references') {
					return false
				}
			}
			const branchValues = branch['values']
			if (hasSelector) {
				if (!isArray(branchValues) || branchValues.length === 0) return false
				for (const item of branchValues) {
					if (!isString(item) || seenValues.has(item)) return false
					seenValues.add(item)
				}
			} else if (branchValues !== undefined) {
				return false
			}
			const scopes = branch['scopes']
			const definitions = branch['definitions']
			const references = branch['references']
			if (!isArray(scopes) || !isArray(definitions) || !isArray(references)) return false
			const scopeNames = new Set<string>()
			for (const scope of scopes) {
				if (!isRecord(scope)) return false
				for (const key of Object.keys(scope)) {
					if (key !== 'name' && key !== 'root') return false
				}
				const name = scope['name']
				if (!isNonEmptyString(name) || scopeNames.has(name)) return false
				scopeNames.add(name)
				const root = scope['root']
				if (root !== undefined) {
					if (!isArray(root) || root.length === 0) return false
					for (const seg of root) {
						if (isString(seg)) {
							if (seg.length === 0) return false
						} else if (isNumber(seg)) {
							if (!isNonNegativeInteger(seg) || !isSafeInteger(seg)) return false
						} else if (isArray(seg) && (seg.length === 1 || seg.length === 2)) {
							const from = seg[0]
							const to = seg[1]
							if (!isNonNegativeInteger(from) || !isSafeInteger(from)) return false
							if (
								to !== undefined &&
								(!isNonNegativeInteger(to) || !isSafeInteger(to) || to < from)
							) {
								return false
							}
						} else {
							return false
						}
					}
				}
			}
			const fields: ClosureField[] = []
			for (const def of definitions) {
				if (!isRecord(def)) return false
				for (const key of Object.keys(def)) {
					if (
						key !== 'scope' &&
						key !== 'field' &&
						key !== 'keyed' &&
						key !== 'charset' &&
						key !== 'limit' &&
						key !== 'refused' &&
						key !== 'distinct' &&
						key !== 'required'
					) {
						return false
					}
				}
				const scopeName = def['scope']
				const field = def['field']
				if (!isNonEmptyString(scopeName) || !scopeNames.has(scopeName)) return false
				if (!isArray(field) || field.length === 0) return false
				const typedField: Array<string | number | readonly [from: number, to?: number]> = []
				for (const seg of field) {
					if (isString(seg)) {
						if (seg.length === 0) return false
						typedField.push(seg)
					} else if (isNumber(seg)) {
						if (!isNonNegativeInteger(seg) || !isSafeInteger(seg)) return false
						typedField.push(seg)
					} else if (isArray(seg) && (seg.length === 1 || seg.length === 2)) {
						const from = seg[0]
						const to = seg[1]
						if (!isNonNegativeInteger(from) || !isSafeInteger(from)) return false
						if (
							to !== undefined &&
							(!isNonNegativeInteger(to) || !isSafeInteger(to) || to < from)
						) {
							return false
						}
						typedField.push(to === undefined ? [from] : [from, to])
					} else {
						return false
					}
				}
				if (def['keyed'] !== undefined && !isBoolean(def['keyed'])) return false
				if (def['required'] !== undefined && !isBoolean(def['required'])) return false
				if (def['limit'] !== undefined && !isPositiveInteger(def['limit'])) return false
				const charset = def['charset']
				if (charset !== undefined) {
					if (!isRecord(charset)) return false
					for (const key of Object.keys(charset)) {
						if (key !== 'head' && key !== 'tail') return false
					}
					const head = charset['head']
					const tail = charset['tail']
					if (!isNonEmptyString(head) || !isNonEmptyString(tail)) return false
					for (const list of [head, tail]) {
						for (let i = 0; i < list.length; i += 1) {
							const code = list.charCodeAt(i)
							if (code < 0x20 || code > 0x7e || code === 0x22 || code === 0x5c) return false
						}
					}
				}
				const refused = def['refused']
				if (refused !== undefined && (!isArray(refused) || !refused.every(isString))) return false
				const distinct = def['distinct']
				if (distinct !== undefined) {
					if (!isArray(distinct)) return false
					for (const other of distinct) {
						if (!isNonEmptyString(other) || !scopeNames.has(other)) return false
					}
				}
				fields.push(typedField)
			}
			for (const ref of references) {
				if (!isRecord(ref)) return false
				for (const key of Object.keys(ref)) {
					if (key !== 'field' && key !== 'scopes' && key !== 'literals' && key !== 'limit') {
						return false
					}
				}
				const field = ref['field']
				const refScopes = ref['scopes']
				const literals = ref['literals']
				if (!isArray(field) || field.length === 0) return false
				const typedField: Array<string | number | readonly [from: number, to?: number]> = []
				for (const seg of field) {
					if (isString(seg)) {
						if (seg.length === 0) return false
						typedField.push(seg)
					} else if (isNumber(seg)) {
						if (!isNonNegativeInteger(seg) || !isSafeInteger(seg)) return false
						typedField.push(seg)
					} else if (isArray(seg) && (seg.length === 1 || seg.length === 2)) {
						const from = seg[0]
						const to = seg[1]
						if (!isNonNegativeInteger(from) || !isSafeInteger(from)) return false
						if (
							to !== undefined &&
							(!isNonNegativeInteger(to) || !isSafeInteger(to) || to < from)
						) {
							return false
						}
						typedField.push(to === undefined ? [from] : [from, to])
					} else {
						return false
					}
				}
				if (!isArray(refScopes)) return false
				for (const refScope of refScopes) {
					if (!isNonEmptyString(refScope) || !scopeNames.has(refScope)) return false
				}
				if (literals !== undefined && (!isArray(literals) || !literals.every(isString))) {
					return false
				}
				if (refScopes.length === 0 && (literals === undefined || literals.length === 0)) {
					return false
				}
				if (ref['limit'] !== undefined && !isPositiveInteger(ref['limit'])) return false
				fields.push(typedField)
			}
			for (let i = 0; i < fields.length; i += 1) {
				const left = fields[i]
				if (left === undefined) continue
				for (let j = i + 1; j < fields.length; j += 1) {
					const right = fields[j]
					if (right !== undefined && matchesClosureFieldOverlap(left, right)) return false
				}
			}
		}
		return true
	})
}

/**
 * Checks whether a value is a valid {@link ClosureMaskState}.
 *
 * @param value - The value to inspect
 * @returns True if the value satisfies `ClosureMaskState`; false otherwise
 *
 * @example
 * ```ts
 * isClosureMaskState(null) // false
 * ```
 */
export function isClosureMaskState(value: unknown): value is ClosureMaskState {
	return holds(() => {
		if (!isRecord(value)) return false
		for (const key of Object.keys(value)) {
			if (
				key !== 'key' &&
				key !== 'accepted' &&
				key !== 'free' &&
				key !== 'phase' &&
				key !== 'inner' &&
				key !== 'branch' &&
				key !== 'frames' &&
				key !== 'names' &&
				key !== 'held'
			) {
				return false
			}
		}
		const phase = value['phase']
		const branch = value['branch']
		const frames = value['frames']
		const names = value['names']
		const held = value['held']
		const innerState = value['inner']
		if (
			!isString(value['key']) ||
			!isBoolean(value['accepted']) ||
			!isBoolean(value['free']) ||
			(phase !== 'open' && phase !== 'idle' && phase !== 'spent') ||
			!isRecord(innerState) ||
			!isString(innerState['key']) ||
			!isBoolean(innerState['accepted']) ||
			!isBoolean(innerState['free']) ||
			(branch !== undefined && (!isNonNegativeInteger(branch) || !isSafeInteger(branch))) ||
			!isArray(frames) ||
			!isRecord(names) ||
			!isArray(held)
		) {
			return false
		}
		for (const frame of frames) {
			if (!isRecord(frame)) return false
			const fPhase = frame['phase']
			if (fPhase === 'scalar') continue
			if (fPhase === 'object') {
				const stage = frame['stage']
				if (
					(stage !== 'open' &&
						stage !== 'key' &&
						stage !== 'colon' &&
						stage !== 'value' &&
						stage !== 'after') ||
					!isNonNegativeInteger(frame['count']) ||
					!isSafeInteger(frame['count']) ||
					(frame['name'] !== undefined && !isString(frame['name']))
				) {
					return false
				}
				continue
			}
			if (fPhase === 'array') {
				const stage = frame['stage']
				if (
					(stage !== 'open' && stage !== 'value' && stage !== 'after') ||
					!isNonNegativeInteger(frame['count']) ||
					!isSafeInteger(frame['count'])
				) {
					return false
				}
				continue
			}
			if (fPhase === 'string') {
				const role = frame['role']
				const esc = frame['escape']
				const owed = frame['owed']
				if (
					(role !== 'plain' &&
						role !== 'selector' &&
						role !== 'definition' &&
						role !== 'reference') ||
					!isString(frame['text']) ||
					!isNonNegativeInteger(esc) ||
					esc > 5 ||
					!isNonNegativeInteger(owed) ||
					owed > 3 ||
					(frame['index'] !== undefined &&
						(!isNonNegativeInteger(frame['index']) || !isSafeInteger(frame['index'])))
				) {
					return false
				}
				continue
			}
			return false
		}
		for (const list of Object.values(names)) {
			if (!isArray(list) || !list.every(isString)) return false
		}
		for (const pair of held) {
			if (!isArray(pair) || pair.length !== 2 || !isString(pair[0]) || !isString(pair[1])) {
				return false
			}
		}
		return true
	})
}
