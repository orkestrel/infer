import type { JSONValue } from '@orkestrel/contract'
import type { StudyDriverInterface, StudySessionInterface, StudyTrial } from '@orkestrel/study'
import type { StudyDriverOptions } from '@orkestrel/study/server'
import type {
	StudyGenerationProvider,
	StudyGenerationRuntime,
	StudyGenerationSettings,
} from '../types.js'
import { StudyError } from '@orkestrel/study'
import { STUDY_AGREEMENT_ARMS, STUDY_CONSUMER_ARM } from '../constants.js'
import { readStudyGenerationSettings } from '../helpers.js'
import { isStudyGenerationProvider, isStudyGenerationRuntime } from '../validators.js'
import { StudyAgreementSession } from '../sessions/StudyAgreementSession.js'
import { StudyConsumerSession } from '../sessions/StudyConsumerSession.js'

/**
 * Opens a fresh session for each generation trial over the admitted learn and Ollama entries.
 * @remarks
 * The `learn` and `flipped` arms open an agreement session, the second with its planted fault; the
 * `agent` arm opens a consumer session.
 * @example await new StudyGenerationDriver(options).open(trial, signal)
 */
export class StudyGenerationDriver implements StudyDriverInterface {
	readonly #options: StudyDriverOptions
	readonly #subject: StudyGenerationRuntime
	readonly #provider: StudyGenerationProvider
	readonly #settings: StudyGenerationSettings

	constructor(options: StudyDriverOptions) {
		this.#settings = readStudyGenerationSettings(options.profile)
		if (!isStudyGenerationRuntime(options.subject) || !isStudyGenerationProvider(options.provider))
			throw new StudyError('CONFIG', 'Generation requires the admitted learn and Ollama entries')
		this.#options = options
		this.#subject = options.subject
		this.#provider = options.provider
	}

	/** Opens a fresh session for one scheduled trial.
	 * @param trial - The scheduled trial, whose arm selects its session.
	 * @param signal - The trial's cancellation.
	 * @param seed - A seeded execution's checkpoint; generation trials open fresh, so one refuses.
	 * @returns The trial's session.
	 * @throws StudyError - Thrown with code `CONFIG` for a seed or an undeclared arm.
	 * @example await driver.open({ id: 'r1-s1-a1', scenario: 'agreement-001', arm: 'learn', repetition: 1 }, signal)
	 */
	async open(
		trial: StudyTrial,
		signal: AbortSignal,
		seed?: JSONValue,
	): Promise<StudySessionInterface> {
		signal.throwIfAborted()
		if (seed !== undefined) throw new StudyError('CONFIG', 'Generation trials open fresh')
		const shared = {
			...this.#options,
			subject: this.#subject,
			provider: this.#provider,
			settings: this.#settings,
			signal,
		}
		if (STUDY_AGREEMENT_ARMS.includes(trial.arm))
			return new StudyAgreementSession({ ...shared, flipped: trial.arm === 'flipped' })
		if (trial.arm !== STUDY_CONSUMER_ARM)
			throw new StudyError('CONFIG', `Generation declares no arm ${JSON.stringify(trial.arm)}`)
		return new StudyConsumerSession(shared)
	}
}
