import type { StudyDriverOptions } from '@orkestrel/study/server'

/** Names the Ollama routes a recorded request goes to; mirrors Ollama's `/api/chat` and `/api/generate` routes. */
export type StudyQwen35Route = '/api/chat' | '/api/generate'

/**
 * Holds one goal's public input: the Ollama route and the request body sent to it, byte for byte.
 * @remarks
 * `body` is the JSON text of the request, so the key order a renderer reads is the order the file holds. Its `model` member is the profile's provider model.
 * @example const input: StudyQwen35Input = { route: '/api/chat', body: '{"model":"sealed-qwen3.5:0.8b","messages":[]}' }
 */
export interface StudyQwen35Input {
	readonly route: StudyQwen35Route
	readonly body: string
}

/**
 * Holds the driver's settings a profile carries: the daemon's log file, relative to the consumer root, whose appended lines name a drafted request's acceptance.
 * @example const settings: StudyQwen35Settings = { log: 'tmp/studies/s1-sets/daemon.log' }
 */
export interface StudyQwen35Settings {
	readonly log: string
}

/**
 * Holds one request the daemon was asked to draft on: its accepted and generated draft tokens, and the daemon log line that reports them.
 * @example const draft: StudyQwen35Draft = { accepted: 12, generated: 20, line: 'draft acceptance = 0.60000 ( 12 accepted / 20 generated)' }
 */
export interface StudyQwen35Draft {
	readonly accepted: number
	readonly generated: number
	readonly line: string
}

/**
 * Holds one grader-owned criterion's assertion: the rule it states, and any members the rule reads.
 * @remarks
 * The rule `recorded` judges that a trial retained Ollama's reply; every other rule is read by learn's later reading, which grades learn's answers against the sealed recording.
 * @example const assertion: StudyQwen35Assertion = { rule: 'recorded', stratum: 'disc' }
 */
export interface StudyQwen35Assertion {
	readonly rule: string
	readonly [member: string]: unknown
}

/** Adds the validated settings and cancellation to the driver options.
 * @example const options: StudyQwen35SessionOptions = { ...driverOptions, settings, signal }
 */
export interface StudyQwen35SessionOptions extends StudyDriverOptions {
	readonly settings: StudyQwen35Settings
	readonly signal: AbortSignal
}
