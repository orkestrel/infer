import type { StudyDriverInterface, StudyJudgment } from '@orkestrel/study'
import type {
	StudyAdapterInterface,
	StudyAdjudication,
	StudyDriverOptions,
	StudyValidation,
} from '@orkestrel/study/server'
import { StudyError } from '@orkestrel/study'
import { gradeStudyEvidence } from '@orkestrel/study/server'
import { StudyQwen35Driver } from '../drivers/StudyQwen35Driver.js'
import {
	judgeStudyQwen35,
	readStudyQwen35Settings,
	scanStudyQwen35Declaration,
} from '../helpers.js'

/**
 * Validates the Qwen3.5 declarations, opens their driver, and grades whether each trial retained Ollama's reply.
 * @example new StudyQwen35Adapter().validate(declaration)
 */
export class StudyQwen35Adapter implements StudyAdapterInterface {
	/** Refuses a declaration the driver cannot run, naming every fault.
	 * @param input - The parsed declaration, scenarios, rubric, and profile.
	 * @throws StudyError - Thrown with code `CONFIG` naming each fault.
	 * @example new StudyQwen35Adapter().validate(declaration)
	 */
	validate(input: StudyValidation): void {
		readStudyQwen35Settings(input.profile)
		const findings = scanStudyQwen35Declaration(input)
		if (findings.length > 0) throw new StudyError('CONFIG', findings.join('; '))
	}

	/** Opens the driver over the profile.
	 * @param options - The admitted entries and the profile.
	 * @returns The driver.
	 * @example new StudyQwen35Adapter().driver(options)
	 */
	driver(options: StudyDriverOptions): StudyDriverInterface {
		return new StudyQwen35Driver(options)
	}

	/** Grades a sealed result: each trial's `recorded` criterion; every other rule stays `unknown`.
	 * @param input - The sealed result's manifest, attempts, evidence, and rubric.
	 * @returns A judgment per trial and criterion.
	 * @example new StudyQwen35Adapter().grade(adjudication)
	 */
	grade(input: StudyAdjudication): readonly StudyJudgment[] {
		return gradeStudyEvidence(input, judgeStudyQwen35)
	}
}
