import type { QuantizationRecipe, SchemaDocument } from '@orkestrel/infer'
import type {
	EvaluationArm,
	EvaluationFile,
	EvaluationLogits,
	EvaluationManifest,
	EvaluationModel,
	EvaluationOpening,
	EvaluationPack,
	EvaluationProfile,
	EvaluationReading,
	EvaluationRecord,
	EvaluationRole,
	EvaluationRow,
	EvaluationSuite,
	ParityCandidate,
	ParityLine,
	ParityPoint,
	ParityReference,
	ParityWindow,
} from './types.ts'
import {
	arrayOf,
	isBoolean,
	isFiniteNumber,
	isInteger,
	isNonEmptyString,
	isRecord,
	isString,
	literalOf,
	recordOf,
} from '@orkestrel/contract'
import { EVALUATION_SCHEMAS } from './constants.ts'

/** Checks whether a value is a non-negative safe integer.
 * @example isEvaluationIndex(0) // true
 */
export function isEvaluationIndex(value: unknown): value is number {
	return isInteger(value) && value >= 0 && Number.isSafeInteger(value)
}

/** Checks whether a value is a positive safe integer.
 * @example isEvaluationCount(0) // false
 */
export function isEvaluationCount(value: unknown): value is number {
	return isEvaluationIndex(value) && value > 0
}

/** Checks whether a value is a lowercase hexadecimal SHA-256 digest.
 * @example isEvaluationDigest('a'.repeat(64)) // true
 */
export function isEvaluationDigest(value: unknown): value is string {
	return isString(value) && /^[0-9a-f]{64}$/u.test(value)
}

/** Checks whether a value names a shipped quantization recipe.
 * @example isEvaluationRecipe('Q4_K_M') // true
 */
export function isEvaluationRecipe(value: unknown): value is QuantizationRecipe {
	return literalOf('Q8_0', 'Q4_K_M')(value)
}

/** Checks whether a value is a plain JSON Schema object.
 * @example isEvaluationSchema({ type: 'object' }) // true
 */
export function isEvaluationSchema(value: unknown): value is SchemaDocument {
	return isRecord(value)
}

/** Checks whether a value names a file and its digest.
 * @example isEvaluationFile({ path: 'dev.jsonl', sha256: 'a'.repeat(64) }) // true
 */
export function isEvaluationFile(value: unknown): value is EvaluationFile {
	return recordOf({ path: isNonEmptyString, sha256: isEvaluationDigest })(value)
}

/** Checks whether a value names a base file with its recipe and head format.
 * @example isEvaluationModel({}) // false
 */
export function isEvaluationModel(value: unknown): value is EvaluationModel {
	return recordOf({
		name: isNonEmptyString,
		path: isNonEmptyString,
		sha256: isEvaluationDigest,
		context: isEvaluationCount,
		format: isEvaluationRecipe,
		head: isNonEmptyString,
	})(value)
}

/** Checks whether a value names an adapter pack and its base digest.
 * @example isEvaluationPack({ label: 'agent' }) // false
 */
export function isEvaluationPack(value: unknown): value is EvaluationPack {
	return recordOf({
		label: isNonEmptyString,
		path: isNonEmptyString,
		sha256: isEvaluationDigest,
		base: isEvaluationDigest,
	})(value)
}

/** Checks whether a value is an arm.
 * @example isEvaluationArm({ name: 'raw', masked: false }) // true
 */
export function isEvaluationArm(value: unknown): value is EvaluationArm {
	return recordOf({ name: isNonEmptyString, pack: isNonEmptyString, masked: isBoolean }, ['pack'])(
		value,
	)
}

/** Checks whether a value names a suite's part. A sealed suite has none.
 * @example isEvaluationRole('sealed') // false
 */
export function isEvaluationRole(value: unknown): value is EvaluationRole {
	return literalOf('dev', 'anchor', 'smoke')(value)
}

/** Checks whether a value names a suite file.
 * @example isEvaluationSuite({ name: 'g2-dev', role: 'sealed' }) // false
 */
export function isEvaluationSuite(value: unknown): value is EvaluationSuite {
	return recordOf({
		name: isNonEmptyString,
		role: isEvaluationRole,
		path: isNonEmptyString,
		sha256: isEvaluationDigest,
	})(value)
}

/** Checks whether a value is a scoring manifest's shape; `scanManifest` checks what it names.
 * @example isEvaluationManifest({}) // false
 */
export function isEvaluationManifest(value: unknown): value is EvaluationManifest {
	return recordOf({
		schema: literalOf(EVALUATION_SCHEMAS.manifest),
		model: isEvaluationModel,
		packs: arrayOf(isEvaluationPack),
		arms: arrayOf(isEvaluationArm),
		suites: arrayOf(isEvaluationSuite),
		limit: isEvaluationCount,
	})(value)
}

/** Checks whether a value is a suite row with a prompt or token ids, never both.
 * @example isEvaluationRow({ id: 'dev-1', prompt: 'Refund my order' }) // true
 */
export function isEvaluationRow(value: unknown): value is EvaluationRow {
	return (
		recordOf(
			{
				id: isNonEmptyString,
				prompt: isNonEmptyString,
				tokens: arrayOf(isEvaluationIndex),
				schema: isEvaluationSchema,
				limit: isEvaluationCount,
			},
			['prompt', 'tokens', 'schema', 'limit'],
		)(value) && (value.prompt === undefined) !== (value.tokens === undefined)
	)
}

/** Checks whether a value is a record's kept logits.
 * @example isEvaluationLogits({ ids: [1], values: [0.5], sha256: 'a'.repeat(64) }) // true
 */
export function isEvaluationLogits(value: unknown): value is EvaluationLogits {
	return recordOf({
		ids: arrayOf(isEvaluationIndex),
		values: arrayOf(isFiniteNumber),
		sha256: isEvaluationDigest,
	})(value)
}

/** Checks whether a value is what the page measured over one step.
 * @example isEvaluationReading({}) // false
 */
export function isEvaluationReading(value: unknown): value is EvaluationReading {
	return recordOf(
		{
			tokens: arrayOf(isEvaluationIndex),
			text: isString,
			reason: isNonEmptyString,
			computed: isEvaluationIndex,
			bind: isFiniteNumber,
			prefill: isFiniteNumber,
			decode: isFiniteNumber,
			logits: isEvaluationLogits,
		},
		['logits'],
	)(value)
}

/** Checks whether a value is one record of a run's output.
 * @example isEvaluationRecord({}) // false
 */
export function isEvaluationRecord(value: unknown): value is EvaluationRecord {
	return recordOf(
		{
			schema: literalOf(EVALUATION_SCHEMAS.record),
			key: isNonEmptyString,
			suite: isNonEmptyString,
			id: isNonEmptyString,
			arm: isNonEmptyString,
			reuse: literalOf('shared', 'cold'),
			rows: isEvaluationCount,
			context: isEvaluationCount,
			tokens: arrayOf(isEvaluationIndex),
			text: isString,
			reason: isNonEmptyString,
			computed: isEvaluationIndex,
			bind: isFiniteNumber,
			prefill: isFiniteNumber,
			decode: isFiniteNumber,
			logits: isEvaluationLogits,
		},
		['logits'],
	)(value)
}

/** Checks whether a value is a runtime profile.
 * @example isEvaluationProfile({}) // false
 */
export function isEvaluationProfile(value: unknown): value is EvaluationProfile {
	return recordOf({
		context: isEvaluationCount,
		cache: literalOf('Q8_0'),
		budget: isEvaluationCount,
		adapters: isEvaluationCount,
		bindings: isEvaluationCount,
		browser: isNonEmptyString,
	})(value)
}

/** Checks whether a value is a run's opening line.
 * @example isEvaluationOpening({}) // false
 */
export function isEvaluationOpening(value: unknown): value is EvaluationOpening {
	return recordOf({
		schema: literalOf(EVALUATION_SCHEMAS.opening),
		manifest: isEvaluationDigest,
		steps: isEvaluationIndex,
		model: isEvaluationDigest,
		profile: isEvaluationProfile,
	})(value)
}

/** Checks whether a value is one reference window's shape; `scanReference` checks its extents.
 * @example isParityWindow({}) // false
 */
export function isParityWindow(value: unknown): value is ParityWindow {
	return recordOf({
		id: isNonEmptyString,
		stratum: literalOf('target', 'general'),
		context: isEvaluationCount,
		tokens: arrayOf(isEvaluationIndex),
		positions: arrayOf(isEvaluationIndex),
		bearing: arrayOf(isBoolean),
	})(value)
}

/** Checks whether a value names a shipped file the reference judges.
 * @example isParityCandidate({ format: 'Q4_K_M', head: 'Q6_K', sha256: 'a'.repeat(64) }) // true
 */
export function isParityCandidate(value: unknown): value is ParityCandidate {
	return recordOf({
		format: isEvaluationRecipe,
		head: isNonEmptyString,
		sha256: isEvaluationDigest,
	})(value)
}

/** Checks whether a value is a reference document's shape; `scanReference` checks what it holds.
 * @example isParityReference({}) // false
 */
export function isParityReference(value: unknown): value is ParityReference {
	return recordOf({
		schema: literalOf(EVALUATION_SCHEMAS.reference),
		origin: isNonEmptyString,
		precision: literalOf('F32'),
		weights: isEvaluationDigest,
		vocabulary: isEvaluationCount,
		candidates: arrayOf(isParityCandidate),
		windows: arrayOf(isParityWindow),
		logits: isEvaluationFile,
	})(value)
}

/** Checks whether a value is one compared position.
 * @example isParityPoint({}) // false
 */
export function isParityPoint(value: unknown): value is ParityPoint {
	return recordOf({
		bearing: isBoolean,
		divergence: isFiniteNumber,
		reference: isFiniteNumber,
		shipped: isFiniteNumber,
		match: isBoolean,
		logit: isFiniteNumber,
	})(value)
}

/** Checks whether a value is one window's line of a parity journal.
 * @example isParityLine({}) // false
 */
export function isParityLine(value: unknown): value is ParityLine {
	return recordOf({
		schema: literalOf(EVALUATION_SCHEMAS.line),
		reference: isEvaluationDigest,
		model: isEvaluationDigest,
		window: isNonEmptyString,
		points: arrayOf(isParityPoint),
	})(value)
}
