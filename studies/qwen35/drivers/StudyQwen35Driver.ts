import type { JSONValue } from '@orkestrel/contract'
import type { StudyDriverInterface, StudySessionInterface, StudyTrial } from '@orkestrel/study'
import type { StudyDriverOptions } from '@orkestrel/study/server'
import type { StudyQwen35Settings } from '../types.js'
import { StudyError } from '@orkestrel/study'
import { STUDY_QWEN35_ARM } from '../constants.js'
import { readStudyQwen35Settings } from '../helpers.js'
import { StudyQwen35Session } from '../sessions/StudyQwen35Session.js'

/**
 * Opens a fresh session for each trial of a Qwen3.5 recording.
 * @example await new StudyQwen35Driver(options).open(trial, signal)
 */
export class StudyQwen35Driver implements StudyDriverInterface {
	readonly #options: StudyDriverOptions
	readonly #settings: StudyQwen35Settings

	constructor(options: StudyDriverOptions) {
		this.#settings = readStudyQwen35Settings(options.profile)
		this.#options = options
	}

	/** Opens a fresh session for one scheduled trial.
	 * @param trial - The scheduled trial.
	 * @param signal - The trial's cancellation.
	 * @param seed - A seeded execution's checkpoint; these trials open fresh, so one refuses.
	 * @returns The trial's session.
	 * @throws StudyError - Thrown with code `CONFIG` for a seed or an undeclared arm.
	 * @example await driver.open({ id: 'r1-s1-a1', scenario: 'renders-001', arm: 'ollama', repetition: 1 }, signal)
	 */
	async open(
		trial: StudyTrial,
		signal: AbortSignal,
		seed?: JSONValue,
	): Promise<StudySessionInterface> {
		signal.throwIfAborted()
		if (seed !== undefined) throw new StudyError('CONFIG', 'Qwen3.5 trials open fresh')
		if (trial.arm !== STUDY_QWEN35_ARM)
			throw new StudyError('CONFIG', `Qwen3.5 declares no arm ${JSON.stringify(trial.arm)}`)
		return new StudyQwen35Session({ ...this.#options, settings: this.#settings, signal })
	}
}
