import type { StudyAgreementEntry, StudyAgreementReplay } from './types.js'
import { attempt, isArray, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { matchesStudyKeys, renderStudyAgreementEntry } from './helpers.js'
import {
	isStudyAgreementAssertion,
	isStudyAgreementChoice,
	isStudyAgreementContinuation,
} from './validators.js'

/**
 * Parses one position's replay text back into its entry, admitting only the text `renderStudyAgreementEntry` renders for it.
 * @param text - The text.
 * @returns The entry, or undefined when the text holds no chosen token, a byte outside 0 to 255, a log-probability that is not finite, or any spelling the renderer does not write.
 * @example parseStudyAgreementEntry('33=-0.1 33=-0.1')?.top.length // 1
 */
export function parseStudyAgreementEntry(text: string): StudyAgreementEntry | undefined {
	const choices = text.split(' ').map((part) => {
		const at = part.lastIndexOf('=')
		const bytes = part.slice(0, Math.max(0, at))
		return {
			bytes: bytes.length === 0 ? [] : bytes.split(',').map(Number),
			logprob: at < 0 ? Number.NaN : Number(part.slice(at + 1)),
		}
	})
	const [chosen, ...top] = choices
	if (chosen === undefined || !choices.every(isStudyAgreementChoice)) return undefined
	const entry = { ...chosen, top }
	return renderStudyAgreementEntry(entry) === text ? entry : undefined
}

/**
 * Parses a replay's committed JSON text, admitting the whole value against the shape `renderStudyAgreementReplay` writes.
 * @param text - The text.
 * @returns The replay, or undefined when the text is no JSON, a member is missing, malformed, or undeclared, or a position's text does not parse.
 * @example parseStudyAgreementReplay('{}') // undefined
 */
export function parseStudyAgreementReplay(text: string): StudyAgreementReplay | undefined {
	const parsed = attempt(() => parseJSON(text))
	const value = parsed.success ? parsed.value : undefined
	if (
		!isRecord(value) ||
		!matchesStudyKeys(value, ['version', 'sources', 'criteria', 'scenarios']) ||
		value.version !== '1' ||
		!isArray(value.sources) ||
		!isArray(value.criteria) ||
		!isArray(value.scenarios)
	)
		return undefined
	const sources = value.sources.flatMap((source) =>
		isRecord(source) &&
		matchesStudyKeys(source, ['result', 'seal', 'date']) &&
		isString(source.result) &&
		isString(source.seal) &&
		isString(source.date)
			? [{ result: source.result, seal: source.seal, date: source.date }]
			: [],
	)
	const criteria = value.criteria.flatMap((criterion) =>
		isRecord(criterion) &&
		matchesStudyKeys(criterion, ['id', 'goal', 'assertion']) &&
		isString(criterion.id) &&
		isString(criterion.goal) &&
		isRecord(criterion.assertion) &&
		matchesStudyKeys(criterion.assertion, ['stratum', 'main', 'reserve', 'shift']) &&
		isStudyAgreementAssertion(criterion.assertion)
			? [{ id: criterion.id, goal: criterion.goal, assertion: criterion.assertion }]
			: [],
	)
	const scenarios = value.scenarios.flatMap((scenario) => {
		if (
			!isRecord(scenario) ||
			!matchesStudyKeys(scenario, ['id', 'prompt', 'continuation']) ||
			!isString(scenario.id) ||
			!isString(scenario.prompt) ||
			!isRecord(scenario.continuation) ||
			!matchesStudyKeys(scenario.continuation, ['prompt', 'completion', 'reason', 'entries']) ||
			!isArray(scenario.continuation.entries)
		)
			return []
		const { entries, ...counts } = scenario.continuation
		const read = entries.flatMap((entry) => {
			const parsedEntry = isString(entry) ? parseStudyAgreementEntry(entry) : undefined
			return parsedEntry === undefined ? [] : [parsedEntry]
		})
		const continuation = { ...counts, entries: read }
		return read.length === entries.length && isStudyAgreementContinuation(continuation)
			? [{ id: scenario.id, prompt: scenario.prompt, continuation }]
			: []
	})
	if (
		sources.length !== value.sources.length ||
		criteria.length !== value.criteria.length ||
		scenarios.length !== value.scenarios.length
	)
		return undefined
	return {
		sources,
		recording: {
			continuations: new Map(scenarios.map((scenario) => [scenario.id, scenario.continuation])),
			prompts: new Map(scenarios.map((scenario) => [scenario.id, scenario.prompt])),
			criteria,
		},
	}
}
