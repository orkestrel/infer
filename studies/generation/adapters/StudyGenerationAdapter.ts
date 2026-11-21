import type { StudyDriverInterface, StudyJudgment } from '@orkestrel/study'
import type {
	StudyAdapterInterface,
	StudyAdjudication,
	StudyDriverOptions,
	StudyValidation,
} from '@orkestrel/study/server'
import { StudyError } from '@orkestrel/study'
import { gradeStudyEvidence } from '@orkestrel/study/server'
import {
	judgeStudyAgreement,
	judgeStudyConsumer,
	matchesStudyAgreementArms,
	readStudyGenerationSettings,
	scanStudyGenerationDeclaration,
} from '../helpers.js'
import { StudyGenerationDriver } from '../drivers/StudyGenerationDriver.js'

/**
 * Validates the agreement and consumer declarations, opens the generation driver, and grades their sealed evidence.
 * @example new StudyGenerationAdapter().validate(declaration)
 */
export class StudyGenerationAdapter implements StudyAdapterInterface {
	/** Refuses a declaration the generation driver cannot run, naming every fault.
	 * @param input - The parsed declaration, scenarios, rubric, and profile.
	 * @throws StudyError - Thrown with code `CONFIG` naming each fault.
	 * @example new StudyGenerationAdapter().validate(declaration)
	 */
	validate(input: StudyValidation): void {
		readStudyGenerationSettings(input.profile)
		const findings = scanStudyGenerationDeclaration(input)
		if (findings.length > 0) throw new StudyError('CONFIG', findings.join('; '))
	}

	/** Opens the generation driver over the admitted entries.
	 * @param options - The admitted entries, the profile, and the trial's sidecar and replay.
	 * @returns The driver.
	 * @example new StudyGenerationAdapter().driver(options)
	 */
	driver(options: StudyDriverOptions): StudyDriverInterface {
		return new StudyGenerationDriver(options)
	}

	/** Grades a sealed result: each agreement stratum's floor and bar, or each consumer turn's divergence and invariants.
	 * @param input - The sealed result's manifest, attempts, evidence, and rubric.
	 * @returns A judgment per trial and criterion; missing evidence stays unknown.
	 * @example new StudyGenerationAdapter().grade(adjudication)
	 */
	grade(input: StudyAdjudication): readonly StudyJudgment[] {
		return matchesStudyAgreementArms(input.manifest.definition.arms)
			? gradeStudyEvidence(input, (target) => judgeStudyAgreement(target, input))
			: gradeStudyEvidence(input, judgeStudyConsumer)
	}
}
