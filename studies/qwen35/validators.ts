import type { StudyQwen35Assertion, StudyQwen35Input, StudyQwen35Settings } from './types.js'
import { isRecord, isString, parseJSON } from '@orkestrel/contract'

/**
 * Checks whether a goal's input names an Ollama route and a body that is a JSON object naming its model.
 * @param value - The candidate input.
 * @returns True if the route is one of Ollama's two and the body parses to an object with a `model` string and no other member beside them; false otherwise.
 * @example isStudyQwen35Input({ route: '/api/chat', body: '{"model":"m"}' }) // true
 */
export function isStudyQwen35Input(value: unknown): value is StudyQwen35Input {
	if (
		!isRecord(value) ||
		(value.route !== '/api/chat' && value.route !== '/api/generate') ||
		!isString(value.body) ||
		Object.keys(value).length !== 2
	)
		return false
	const body = parseJSON(value.body)
	return isRecord(body) && isString(body.model)
}

/**
 * Checks whether a profile's settings name the daemon log.
 * @param value - The candidate settings.
 * @returns True if `log` is a non-empty string and no other member is present; false otherwise.
 * @example isStudyQwen35Settings({ log: 'tmp/studies/daemon.log' }) // true
 */
export function isStudyQwen35Settings(value: unknown): value is StudyQwen35Settings {
	return (
		isRecord(value) && isString(value.log) && value.log !== '' && Object.keys(value).length === 1
	)
}

/**
 * Checks whether a criterion's assertion names a rule.
 * @param value - The candidate assertion.
 * @returns True if it is an object whose `rule` is a non-empty string; false otherwise.
 * @example isStudyQwen35Assertion({ rule: 'recorded' }) // true
 */
export function isStudyQwen35Assertion(value: unknown): value is StudyQwen35Assertion {
	return isRecord(value) && isString(value.rule) && value.rule !== ''
}
