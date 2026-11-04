import type { AuditFault } from '@orkestrel/contract'
import type { ProgramResult } from '@orkestrel/program'
import type { Ambiguity, Recipe } from '@orkestrel/interpret'
import { createNarrator, findFieldDescription } from '@orkestrel/interpret'
import { formatField } from '@orkestrel/reason'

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
