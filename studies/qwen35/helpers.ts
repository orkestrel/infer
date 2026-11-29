import type { StudyEvidence } from '@orkestrel/study'
import type { StudyGradeTarget, StudyGradeVerdict, StudyValidation } from '@orkestrel/study/server'
import type { StudyQwen35Draft, StudyQwen35Settings } from './types.js'
import { isArray, isNumber, isRecord, parseJSON } from '@orkestrel/contract'
import { StudyError } from '@orkestrel/study'
import { closeSync, fstatSync, openSync, readSync } from 'node:fs'
import {
	STUDY_QWEN35_ACCEPTANCE,
	STUDY_QWEN35_ARM,
	STUDY_QWEN35_DRIVER,
	STUDY_QWEN35_GOAL,
	STUDY_QWEN35_RETAINED,
} from './constants.js'
import { isStudyQwen35Assertion, isStudyQwen35Input, isStudyQwen35Settings } from './validators.js'

/**
 * Checks a profile the driver runs under, and returns its settings.
 * @param profile - The resolved execution profile.
 * @returns The profile's validated settings.
 * @throws StudyError - Thrown with code `CONFIG` when the profile declares no provider, a judge or triage model, or malformed settings.
 * @example readStudyQwen35Settings(profile).log
 */
export function readStudyQwen35Settings(profile: StudyValidation['profile']): StudyQwen35Settings {
	const settings = profile.settings
	if (
		!isStudyQwen35Settings(settings) ||
		profile.provider === undefined ||
		profile.provider.judge !== undefined ||
		profile.provider.triage !== undefined
	)
		throw new StudyError('CONFIG', 'The Qwen3.5 profile needs a provider and a `log` setting')
	return settings
}

/**
 * Scans a declaration for what the driver cannot run: another driver or arm, a scenario that declares anything but the one goal with a valid request for the profile's model, or a criterion the grader cannot read.
 * @param input - The declaration, its scenarios, its rubric, and the profile.
 * @returns A finding per fault, each naming its scenario or criterion; empty when the declaration fits.
 * @example scanStudyQwen35Declaration(input) // []
 */
export function scanStudyQwen35Declaration(input: StudyValidation): readonly string[] {
	const { definition, scenarios, rubric, profile } = input
	const family =
		definition.driver === STUDY_QWEN35_DRIVER &&
		definition.arms.length === 1 &&
		definition.arms[0] === STUDY_QWEN35_ARM
			? []
			: [
					`driver ${JSON.stringify(definition.driver)} with arms ${JSON.stringify(definition.arms)} is no Qwen3.5 family`,
				]
	const faulted = scenarios.filter((scenario) => {
		const [goal] = scenario.goals
		if (scenario.goals.length !== 1 || goal?.id !== STUDY_QWEN35_GOAL) return true
		if (!isStudyQwen35Input(goal.input)) return true
		const body = parseJSON(goal.input.body)
		return !isRecord(body) || body.model !== profile.provider?.model
	})
	const unread = rubric.criteria.filter(
		(criterion) =>
			criterion.method !== 'state' ||
			criterion.goal !== STUDY_QWEN35_GOAL ||
			!isStudyQwen35Assertion(criterion.assertion),
	)
	return [
		...family,
		...faulted.map((scenario) => `scenario ${scenario.id} has goals the driver cannot run`),
		...unread.map((criterion) => `criterion ${criterion.id} is no Qwen3.5 criterion`),
	]
}

/**
 * Reads a log file's text from a byte offset to its end.
 * @param path - The file.
 * @param offset - The first byte to read.
 * @returns The text, empty when the file ends at or before the offset.
 * @example readStudyQwen35Log('tmp/daemon.log', 0)
 */
export function readStudyQwen35Log(path: string, offset: number): string {
	const descriptor = openSync(path, 'r')
	try {
		const length = Math.max(0, fstatSync(descriptor).size - offset)
		const bytes = Buffer.alloc(length)
		const read = readSync(descriptor, bytes, 0, length, offset)
		return bytes.subarray(0, read).toString('utf8')
	} finally {
		closeSync(descriptor)
	}
}

/**
 * Reads each draft acceptance line a stretch of daemon log holds.
 * @param text - The log text.
 * @returns Each line's accepted and generated draft tokens with the line, in order.
 * @example readStudyQwen35Drafts('draft acceptance = 0.5 (1 accepted / 2 generated)')[0]?.accepted // 1
 */
export function readStudyQwen35Drafts(text: string): readonly StudyQwen35Draft[] {
	return text.split(/\r?\n/).flatMap((line) => {
		const match = STUDY_QWEN35_ACCEPTANCE.exec(line)
		return match === null ? [] : [{ accepted: Number(match[1]), generated: Number(match[2]), line }]
	})
}

/**
 * Reads how many draft tokens a request body asks for.
 * @param body - The request body's JSON text.
 * @returns The body's `options.draft_num_predict`, or 0 when it names none.
 * @example readStudyQwen35Predict('{"options":{"draft_num_predict":2}}') // 2
 */
export function readStudyQwen35Predict(body: string): number {
	const value = parseJSON(body)
	const options = isRecord(value) ? value.options : undefined
	const predict = isRecord(options) ? options.draft_num_predict : undefined
	return isNumber(predict) ? predict : 0
}

/**
 * Reads the models an `/api/tags` or `/api/ps` reply lists.
 * @param value - The parsed reply.
 * @returns Each listed model as a record; empty when the reply lists none.
 * @example readStudyQwen35Models({ models: [{ name: 'm' }] })[0]?.name // 'm'
 */
export function readStudyQwen35Models(
	value: unknown,
): ReadonlyArray<Readonly<Record<string, unknown>>> {
	return (isRecord(value) && isArray(value.models) ? value.models : []).filter(isRecord)
}

/**
 * Judges one criterion over a trial's retained rows: the `recorded` rule reads whether Ollama answered the request with status 200, and every other rule is `unknown`, which learn's reading judges.
 * @param target - The trial and criterion to judge.
 * @returns The verdict, its reason, and the reply row as its citation; missing evidence is `unknown`.
 * @example judgeStudyQwen35(target).method // 'state'
 */
export function judgeStudyQwen35(target: StudyGradeTarget): StudyGradeVerdict {
	const { assertion } = target.criterion
	const row = target.evidence.findIndex(
		(entry: StudyEvidence) => entry.event === 'reply' && entry.goal === STUDY_QWEN35_GOAL,
	)
	const reply = target.evidence[row]?.value
	const references = row < 0 ? [] : [{ file: 'evidence' as const, row }]
	if (
		!isStudyQwen35Assertion(assertion) ||
		assertion.rule !== STUDY_QWEN35_RETAINED ||
		!isRecord(reply) ||
		!isNumber(reply.status)
	)
		return {
			verdict: 'unknown',
			method: 'state',
			reason: 'No retained reply, or a rule learn’s reading judges',
			references,
		}
	return {
		verdict: reply.status === 200 ? 'achieved' : 'unsuccessful',
		method: 'state',
		reason: `Ollama answered ${reply.status}`,
		references,
	}
}
