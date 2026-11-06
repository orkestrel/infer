import type {
	AuditFault,
	JSONRecord,
	JSONValue,
	ContractShape,
	ObjectShape,
} from '@orkestrel/contract'
import type {
	DecisionModelNeighbor,
	DecisionModelReaderCheck,
	DecisionModelReaderField,
	DecisionModelVocabularyWord,
} from './types.js'
import type { ProgramResult } from '@orkestrel/program'
import type { Ambiguity, Entity, NumberRefusals, ReadNumber, Recipe } from '@orkestrel/interpret'
import { createNarrator, findFieldDescription, scanNumbers, tokenize } from '@orkestrel/interpret'
import { formatField } from '@orkestrel/reason'
import { DECISION_MODEL_WORD_PATTERN } from './constants.js'

/**
 * Checks each proposed field against exact occurrences and the independent interpretation.
 * @example Check a proposal
 * ```ts
 * import { numberShape, objectShape } from '@orkestrel/contract'
 * import { scanNumbers } from '@orkestrel/interpret'
 * import { scanDecisionModelProposal } from '@orkestrel/learn'
 *
 * const shape = objectShape({ amount: numberShape() })
 * const fields = scanDecisionModelProposal(shape, { amount: 25 }, scanNumbers('amount 25'), [], {})
 * fields[0]?.failures // []
 * ```
 */
export function scanDecisionModelProposal(
	shape: ObjectShape,
	proposal: JSONRecord,
	numbers: readonly ReadNumber[],
	assigned: readonly Entity[],
	answers: JSONRecord,
	refusals?: NumberRefusals,
): readonly DecisionModelReaderField[] {
	const claims = Object.fromEntries(
		Object.entries(proposal).map(([field, value]) => {
			const interpreted = assigned.find((entity) => entity.name === field)?.value
			return [field, value ?? (typeof interpreted === 'number' ? interpreted : null)]
		}),
	)
	return Object.entries(shape.properties).map(([field, declaration]) => {
		const value = proposal[field]
		const interpreted = assigned.find((entity) => entity.name === field)
		const inner = declaration.category === 'optional' ? declaration.inner : declaration
		const failures: DecisionModelReaderCheck[] = []
		if (Object.hasOwn(answers, field)) return { field, failures }
		if (value === null || value === undefined) {
			if (interpreted !== undefined) return { field, failures }
			if (declaration.category !== 'optional') failures.push('missing')
			else if (hasDecisionModelRemainder(inner, proposal, numbers)) failures.push('typed')
			return { field, failures }
		}
		if (typeof value !== 'number') failures.push('nonnumeric')
		else {
			if (!matchesDecisionModelNumber(value, numbers)) failures.push('appears')
			else {
				if (
					(interpreted === undefined && (refusals?.omitted ?? 0) > 0) ||
					(interpreted === undefined &&
						refusals?.items.some(
							(entry) =>
								entry.field !== undefined &&
								formatField(entry.field) === field &&
								(entry.reason === 'preceding-word' ||
									entry.reason === 'following-word' ||
									entry.reason === 'unreadable' ||
									entry.reason === 'negation' ||
									entry.reason === 'correction' ||
									entry.reason === 'collection'),
						)) ||
					!matchesDecisionModelSupport(value, claims, numbers, refusals)
				)
					failures.push('support')
				if (!matchesDecisionModelMultiplicity(value, claims, numbers)) failures.push('unshared')
				if (!matchesDecisionModelRevision(value, numbers)) failures.push('superseded')
			}
			if (!matchesDecisionModelAgreement(value, interpreted)) failures.push('disagreement')
		}
		return { field, failures }
	})
}

/**
 * Requires enough exact occurrences without a named neighboring-word doubt for all claims.
 * @example Check occurrence support
 * ```ts
 * import { scanNumbers } from '@orkestrel/interpret'
 * import { matchesDecisionModelSupport } from '@orkestrel/learn'
 *
 * matchesDecisionModelSupport(25, { amount: 25 }, scanNumbers('amount 25')) // true
 * ```
 */
export function matchesDecisionModelSupport(
	value: number,
	proposal: JSONRecord,
	numbers: readonly ReadNumber[],
	refusals?: NumberRefusals,
): boolean {
	const supported = numbers.filter((number) => {
		if (number.value !== value || number.unreadable !== undefined) return false
		const refusal = refusals?.items.find(
			(entry) => entry.start === number.start && entry.end === number.end,
		)
		return refusal === undefined
			? (refusals?.omitted ?? 0) === 0
			: refusal.reason !== 'following-word' && refusal.reason !== 'preceding-word'
	})
	const occurrences = numbers.filter(
		(number) => number.value === value && number.unreadable === undefined,
	)
	return (
		supported.length === occurrences.length ||
		supported.length >= Object.values(proposal).filter((entry) => entry === value).length
	)
}

/**
 * Requires both readers to agree when both supply a value.
 * @example Preserve an interpreted value
 * ```ts
 * import { matchesDecisionModelAgreement } from '@orkestrel/learn'
 *
 * matchesDecisionModelAgreement(null, {
 * 	name: 'amount',
 * 	value: 25,
 * 	confidence: 1,
 * 	provenance: { category: 'extracted' },
 * }) // true
 * ```
 */
export function matchesDecisionModelAgreement(
	value: JSONValue,
	entity: Entity | undefined,
): boolean {
	return value === null || entity === undefined || Object.is(value, entity.value)
}

/**
 * Requires a proposal to equal an exact number read from the message.
 * @example Check a stated value
 * ```ts
 * import { scanNumbers } from '@orkestrel/interpret'
 * import { matchesDecisionModelNumber } from '@orkestrel/learn'
 *
 * matchesDecisionModelNumber(25, scanNumbers('amount 25')) // true
 * ```
 */
export function matchesDecisionModelNumber(value: number, numbers: readonly ReadNumber[]): boolean {
	return numbers.some((number) => number.value === value && number.unreadable === undefined)
}

/**
 * Requires a distinct stated occurrence for each field sharing a proposed value.
 * @example Check shared values
 * ```ts
 * import { scanNumbers } from '@orkestrel/interpret'
 * import { matchesDecisionModelMultiplicity } from '@orkestrel/learn'
 *
 * matchesDecisionModelMultiplicity(25, { amount: 25, income: 25 }, scanNumbers('amount 25')) // false
 * ```
 */
export function matchesDecisionModelMultiplicity(
	value: number,
	proposal: JSONRecord,
	numbers: readonly ReadNumber[],
): boolean {
	return (
		numbers.filter((number) => number.value === value && number.unreadable === undefined).length >=
		Object.values(proposal).filter((candidate) => candidate === value).length
	)
}

/**
 * Finds an unclaimed numeric occurrence that keeps an optional field uncertain.
 * @example Check an empty optional
 * ```ts
 * import { numberShape } from '@orkestrel/contract'
 * import { scanNumbers } from '@orkestrel/interpret'
 * import { hasDecisionModelRemainder } from '@orkestrel/learn'
 *
 * hasDecisionModelRemainder(numberShape({ min: 10 }), {}, scanNumbers('amount 25')) // true
 * ```
 */
export function hasDecisionModelRemainder(
	shape: ContractShape,
	proposal: JSONRecord,
	numbers: readonly ReadNumber[],
): boolean {
	const claimed = Object.values(proposal)
	if (shape.category === 'nullable' || shape.category === 'optional')
		return hasDecisionModelRemainder(shape.inner, proposal, numbers)
	if (shape.category === 'union')
		return shape.variants.some((variant) => hasDecisionModelRemainder(variant, proposal, numbers))
	if (shape.category !== 'number') return false
	return numbers.some(
		(number) =>
			(number.value === undefined || !claimed.includes(number.value)) &&
			number.foreign === undefined &&
			number.reference === undefined &&
			number.unit === undefined &&
			number.yearish !== true &&
			number.phone !== true &&
			number.weak !== true &&
			number.loose !== true &&
			(number.unreadable !== undefined ||
				number.value === undefined ||
				((shape.min === undefined || number.value >= shape.min) &&
					(shape.max === undefined || number.value <= shape.max))),
	)
}

/**
 * Requires at least one exact supporting occurrence without a superseded flag.
 * @example Check a current value
 * ```ts
 * import { scanNumbers } from '@orkestrel/interpret'
 * import { matchesDecisionModelRevision } from '@orkestrel/learn'
 *
 * matchesDecisionModelRevision(25, scanNumbers('amount 25')) // true
 * ```
 */
export function matchesDecisionModelRevision(
	value: number,
	numbers: readonly ReadNumber[],
): boolean {
	return numbers.some(
		(number) =>
			number.value === value &&
			number.unreadable === undefined &&
			number.suspect !== true &&
			number.changed !== true,
	)
}

/**
 * Reads the plain word and the plain two words directly on each side of every readable number.
 * @example
 * scanDecisionModelNeighbors('table for 5.') // [{ text: 'for', value: 5 }, { text: 'table for', value: 5 }]
 */
export function scanDecisionModelNeighbors(text: string): readonly DecisionModelNeighbor[] {
	const numbers = scanNumbers(text)
	const gaps = [...numbers, undefined].map((number, index) =>
		tokenize(text.slice(numbers[index - 1]?.end ?? 0, number?.start ?? text.length)),
	)
	return numbers.flatMap((number, index) => {
		const value = number.unreadable === undefined ? number.value : undefined
		if (value === undefined) return []
		const before = gaps[index] ?? []
		const after = gaps[index + 1] ?? []
		return [
			[before.at(-1)],
			[before.at(-2), before.at(-1)],
			[after[0]],
			[after[0], after[1]],
		].flatMap((words) =>
			words.every((word) => word !== undefined && DECISION_MODEL_WORD_PATTERN.test(word))
				? [{ text: words.join(' '), value }]
				: [],
		)
	})
}

/**
 * Orders candidates by support descending, then by text in code units.
 * @example
 * compareDecisionModelSupport({ text: 'table', support: 1, contradiction: 0 }, { text: 'for', support: 2, contradiction: 0 }) // 1
 */
export function compareDecisionModelSupport(
	left: DecisionModelVocabularyWord,
	right: DecisionModelVocabularyWord,
): number {
	if (left.support !== right.support) return right.support - left.support
	if (left.text === right.text) return 0
	return left.text < right.text ? -1 : 1
}

/**
 * Converts reached subject faults into questions using the recipe's field descriptions.
 * @example
 * buildDecisionModelQuestions(recipe, []).length // 0
 */
export function buildDecisionModelQuestions(
	recipe: Recipe,
	faults: readonly AuditFault[],
): readonly Ambiguity[] {
	const narrator = createNarrator()
	return faults.map((fault) => ({
		field:
			recipe.mappings.find((mapping) => formatField(mapping.field) === formatField(fault.path))
				?.field ?? fault.path,
		question:
			findFieldDescription(recipe.shape, fault.path) ??
			narrator.line('ambiguity.entity', { entity: formatField(fault.path) }),
		candidates: [],
		required: true,
		fault,
	}))
}

/**
 * Describes the findings and authority limits that explain a program outcome.
 * @example
 * buildDecisionModelReasons(result) // ['Two years in business are required.']
 */
export function buildDecisionModelReasons(
	result: ProgramResult,
	faults: readonly AuditFault[] = [],
): readonly string[] {
	const findings = result.qualification.findings.flatMap((finding) =>
		(finding.state === 'met' || (finding.state === 'unread' && faults.length > 0)) &&
		finding.message !== undefined &&
		finding.message.length > 0
			? [finding.message]
			: [],
	)
	const limits = result.determinations.flatMap((determination) =>
		determination.effect === 'limit' && determination.state === 'met'
			? [
					determination.message ??
						`The authority limit ${JSON.stringify(determination.id.slice(0, 120))} applies.`,
				]
			: [],
	)
	const authored = [...new Set([...findings, ...limits])]
	const errors =
		faults.length > 0 && authored.length > 0
			? []
			: result.errors.map((error) => `The program could not decide: ${error}`)
	const reasons = [...authored, ...errors]
	if (reasons.length > 0) return reasons
	if (result.status === 'unrated') return ['The declared rating produced no rated line.']
	if (result.decision === 'approved')
		return ['The declared rules and authority approve this request.']
	if (result.decision === 'denied') return ['The declared rules and authority deny this request.']
	if (result.decision === 'submitted')
		return ['The declared rules require this request to be submitted for review.']
	return ['The declared rules and authority produced no decision.']
}
