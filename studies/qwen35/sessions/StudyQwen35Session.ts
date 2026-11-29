import type { StudyContext, StudyGoal, StudyProduct, StudySessionInterface } from '@orkestrel/study'
import type { StudyQwen35Input, StudyQwen35SessionOptions } from '../types.js'
import { isRecord, isString, parseJSON } from '@orkestrel/contract'
import { StudyError } from '@orkestrel/study'
import { valueToWire } from '@orkestrel/study/server'
import { statSync, watch } from 'node:fs'
import { on } from 'node:events'
import { resolve } from 'node:path'
import { STUDY_QWEN35_GOAL, STUDY_QWEN35_WAIT } from '../constants.js'
import {
	readStudyQwen35Drafts,
	readStudyQwen35Log,
	readStudyQwen35Models,
	readStudyQwen35Predict,
} from '../helpers.js'
import { isStudyQwen35Input } from '../validators.js'

/**
 * Owns one trial: one recorded request to the dedicated Ollama daemon, with the evidence of the model it served and where it held it.
 * @remarks
 * The goal checks that the daemon lists the profile's model at its pinned digest, sends the declared body as it stands to the declared route, retains the status and the parsed reply, and refuses unless the daemon holds the model with `size_vram` 0. A body that asks for draft tokens also retains the daemon log's acceptance lines appended during the request, waiting for the first until `STUDY_QWEN35_WAIT`. A non-200 reply is retained as evidence, not refused. The session loads no learn code and reads no learn answer.
 * @example
 * ```ts
 * const session = new StudyQwen35Session(options)
 * await session.execute({ id: 'ollama', input: { route: '/api/chat', body } }, context)
 * ```
 */
export class StudyQwen35Session implements StudySessionInterface {
	readonly #options: StudyQwen35SessionOptions
	readonly #abort = new AbortController()

	constructor(options: StudyQwen35SessionOptions) {
		this.#options = options
	}

	/** Sends the trial's one request and retains what the daemon answered.
	 * @param goal - The declared goal.
	 * @param context - The goal's admission, evidence, and cancellation.
	 * @returns The reply's status, without a verdict.
	 * @throws StudyError - Thrown with code `CONFIG` for an undeclared goal or malformed input, `CUSTODY` when the daemon lists another digest, and `FAULT` when the model is not loaded on the CPU alone.
	 * @example await session.execute({ id: 'ollama', input }, context)
	 */
	async execute(goal: StudyGoal, context: StudyContext): Promise<StudyProduct> {
		this.#abort.signal.throwIfAborted()
		if (goal.id !== STUDY_QWEN35_GOAL || !isStudyQwen35Input(goal.input))
			throw new StudyError('CONFIG', `The driver runs no goal ${JSON.stringify(goal.id)}`)
		const signal = AbortSignal.any([this.#options.signal, this.#abort.signal, context.signal])
		await this.#verify(goal.id, context, signal)
		const log = resolve(this.#options.settings.log)
		const predict = readStudyQwen35Predict(goal.input.body)
		const offset = predict > 0 ? statSync(log).size : 0
		const status = await this.#send(goal.input, goal.id, context, signal)
		await this.#place(goal.id, context, signal)
		if (predict > 0 && status === 200) await this.#accept(goal.id, context, log, offset, signal)
		return { value: { status }, partial: false }
	}

	/** Releases the trial's pending requests.
	 * @example await session.close()
	 */
	async close(): Promise<void> {
		this.#abort.abort(new StudyError('FAULT', 'The Qwen3.5 session closed'))
	}

	// Reads the daemon's version and checks that it lists the profile's model at its pinned digest.
	async #verify(goal: string, context: StudyContext, signal: AbortSignal): Promise<void> {
		const provider = this.#options.profile.provider
		if (provider === undefined) throw new StudyError('CONFIG', 'The driver requires a provider')
		const version = parseJSON(await this.#read('/api/version', signal))
		const models = readStudyQwen35Models(parseJSON(await this.#read('/api/tags', signal)))
		const listed = models.find((model) => model.name === provider.model)
		const digest = isString(listed?.digest) ? listed.digest : undefined
		await context.evidence.append({
			event: 'identity',
			goal,
			value: valueToWire({
				version: isRecord(version) && isString(version.version) ? version.version : null,
				digest: digest ?? null,
				flash: process.env.OLLAMA_FLASH_ATTENTION ?? null,
			}),
		})
		if (digest !== provider.digest.model)
			throw new StudyError(
				'CUSTODY',
				`The daemon lists ${provider.model} at ${digest ?? 'no digest'}, not the profile’s`,
			)
	}

	// Reads one route with a GET and returns its text.
	async #read(path: string, signal: AbortSignal): Promise<string> {
		const response = await fetch(new URL(path, this.#options.profile.provider?.url), { signal })
		return response.text()
	}

	// Sends the declared body under the goal's admission and retains the status and the parsed reply.
	async #send(
		input: StudyQwen35Input,
		goal: string,
		context: StudyContext,
		signal: AbortSignal,
	): Promise<number> {
		const profile = this.#options.profile
		const bytes = Buffer.byteLength(input.body)
		const ticket = await context.meter.admit({
			role: 'judge',
			tokens: profile.bounds.request.tokens,
			bytes: profile.bounds.request.bytes,
		})
		const began = performance.now()
		try {
			const response = await fetch(new URL(input.route, profile.provider?.url), {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: input.body,
				signal: AbortSignal.any([signal, ticket.signal]),
			})
			const text = await response.text()
			const reply = parseJSON(text)
			const prompt = isRecord(reply) ? reply.prompt_eval_count : undefined
			const completion = isRecord(reply) ? reply.eval_count : undefined
			ticket.finish({
				role: 'judge',
				calls: 1,
				bytes: bytes + Buffer.byteLength(text),
				duration: Math.ceil(performance.now() - began),
				...(typeof prompt === 'number' && typeof completion === 'number'
					? { tokens: prompt + completion }
					: {}),
			})
			await context.evidence.append({
				event: 'reply',
				goal,
				value: valueToWire({ status: response.status, body: reply === undefined ? text : reply }),
			})
			return response.status
		} catch (error) {
			if (!ticket.settled)
				ticket.fail({
					cause: 'infrastructure',
					message: error instanceof Error ? error.message : String(error),
					role: 'judge',
					stop: undefined,
				})
			throw error
		}
	}

	// Retains where the daemon holds its models and refuses unless the model sits on the CPU alone.
	async #place(goal: string, context: StudyContext, signal: AbortSignal): Promise<void> {
		const models = readStudyQwen35Models(parseJSON(await this.#read('/api/ps', signal))).map(
			(model) => ({ name: model.name, vram: model.size_vram }),
		)
		await context.evidence.append({ event: 'placement', goal, value: valueToWire({ models }) })
		if (
			!models.some((model) => model.name === this.#options.profile.provider?.model) ||
			!models.every((model) => model.vram === 0)
		)
			throw new StudyError('FAULT', 'The model is not loaded on the CPU alone')
	}

	// Retains the acceptance lines the daemon logs for this request, waking on each change of its log.
	async #accept(
		goal: string,
		context: StudyContext,
		log: string,
		offset: number,
		signal: AbortSignal,
	): Promise<void> {
		const watcher = watch(log)
		try {
			// The listener starts before the first read, so a line written between them wakes the wait.
			const changes = on(watcher, 'change', {
				signal: AbortSignal.any([signal, AbortSignal.timeout(STUDY_QWEN35_WAIT)]),
			})
			if (readStudyQwen35Drafts(readStudyQwen35Log(log, offset)).length === 0)
				for await (const [event] of changes)
					if (
						event === 'change' &&
						readStudyQwen35Drafts(readStudyQwen35Log(log, offset)).length > 0
					)
						break
		} finally {
			watcher.close()
		}
		await context.evidence.append({
			event: 'draft',
			goal,
			value: valueToWire({ lines: readStudyQwen35Drafts(readStudyQwen35Log(log, offset)) }),
		})
	}
}
