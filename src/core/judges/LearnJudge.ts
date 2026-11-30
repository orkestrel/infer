import type {
	JudgeInterface,
	JudgeQuestion,
	JudgeRequest,
	JudgeResult,
	Refusal,
} from '@orkestrel/agent'
import type {
	BackboneInterface,
	Digest,
	HeadInterface,
	HeadRecord,
	LearnJudgeOptions,
} from '../types.js'
import {
	buildJudgeResult,
	collectQuestionKeys,
	JudgeAbortError,
	JudgeError,
} from '@orkestrel/agent'
import { LEARN_JUDGE_NAME, LEARN_MODEL_PREFIX } from '../constants.js'
import { isLearnError, LearnError } from '../errors.js'
import {
	admitJudgeRequest,
	buildHeadAnswer,
	computeSignature,
	matchesHeadLabels,
	matchesTokenBound,
	quoteFaultText,
} from '../helpers.js'

/**
 * Answers typed questions about a state with a frozen backbone and the heads fitted on its features.
 *
 * @remarks
 * Implements `JudgeInterface` in-process. `ask` admits the request as `AgentJudge` does, encodes the
 * state's text with the backbone's tokenizer, and binds each question to the head whose record's
 * `signature` is the question's `computeSignature`, never to the id the request keys it by. A
 * question no head binds, or whose bound head's labels are not its candidate keys, is refused under
 * its id with every candidate key missing. The backbone then embeds the state once per depth the
 * bound heads read, shallowest first, and each head's distribution becomes its question's answer. A
 * `BackbonePool` as the `backbone` serves concurrent asks, each embed on one leased backbone.
 * `model` is `LEARN_MODEL_PREFIX` followed by the base digest and the head digests in ascending
 * order, joined by `+`, so it changes whenever a file that changes an answer changes.
 *
 * `ask` throws a `JudgeError` coded `QUESTION` before inference for a request `admitJudgeRequest`
 * refuses, a state the tokenizer cannot encode, and a state that encodes to more tokens than the
 * backbone's `limit`. A state of more than `limit` times the tokenizer's `span` UTF-8 bytes refuses
 * before it is encoded, as `matchesTokenBound` reads it, since no encoding of it fits. On a cancel through its signal it throws a `JudgeAbortError` whose `partial`
 * holds the refusals and the answers of every depth that finished. A backbone or head failure
 * rejects with its `LearnError`. Construction refuses a head fitted on another base or reading a
 * depth past the backbone's layers, and two heads that answer one signature, with the `BINDING`
 * code.
 *
 * @example
 * ```ts
 * const judge = new LearnJudge({ backbone, heads: [category, correction] })
 * const result = await judge.ask({ state: 'user: Refund my order', questions }, signal)
 * ```
 */
export class LearnJudge implements JudgeInterface {
	readonly #id: string
	readonly #name: string
	readonly #model: string
	readonly #backbone: BackboneInterface
	readonly #heads: ReadonlyMap<Digest, readonly [head: HeadInterface, record: HeadRecord]>

	/**
	 * Creates a judge over a backbone and the heads fitted on it.
	 *
	 * @param options - The judge's id, name, backbone, and heads
	 */
	constructor(options: LearnJudgeOptions) {
		const backbone = options.backbone
		const heads = options.heads.map((head): readonly [HeadInterface, HeadRecord, Digest] => [
			head,
			head.record,
			head.digest,
		])
		const unbound = heads.find(
			([, record]) =>
				record.base !== backbone.digest || record.depth > backbone.architecture.layers,
		)
		if (unbound !== undefined) {
			throw new LearnError(
				`The head ${quoteFaultText(unbound[2])} does not fit the backbone: it was fitted on the base ${quoteFaultText(unbound[1].base)} at depth ${unbound[1].depth}, and the backbone is the base ${quoteFaultText(backbone.digest)} with ${backbone.architecture.layers} layers.`,
				{ code: 'BINDING', context: { head: unbound[2] } },
			)
		}
		const bindings = new Map(
			heads.map(([head, record]) => [record.signature, [head, record] as const]),
		)
		if (bindings.size !== heads.length) {
			throw new LearnError('Two heads answer one question signature; a signature binds one head.', {
				code: 'BINDING',
			})
		}
		this.#id = options.id ?? crypto.randomUUID()
		this.#name = options.name ?? LEARN_JUDGE_NAME
		this.#model = `${LEARN_MODEL_PREFIX}${[
			backbone.digest,
			...heads.map(([, , digest]) => digest).toSorted(),
		].join('+')}`
		this.#backbone = backbone
		this.#heads = bindings
	}

	get id(): string {
		return this.#id
	}

	get name(): string {
		return this.#name
	}

	get model(): string {
		return this.#model
	}

	/**
	 * Asks every question of the request about its state and returns the merged answers.
	 *
	 * @param request - The state and the questions keyed by caller id
	 * @param signal - Cancels the call; it then throws a `JudgeAbortError` carrying what finished
	 * @returns The answers and the refusals, each keyed by the caller's id
	 */
	async ask(request: JudgeRequest, signal: AbortSignal): Promise<JudgeResult> {
		const model = this.#model
		if (signal.aborted) throw new JudgeAbortError(buildJudgeResult(model, []))
		const [state, questions] = admitJudgeRequest(request)
		const tokens = this.#encode(state)
		const signatures = await Promise.all(
			questions.map(([, question]) => computeSignature(question)),
		)
		const bound = questions.flatMap(
			(
				[id, question],
				index,
			): ReadonlyArray<readonly [string, JudgeQuestion, HeadInterface, HeadRecord]> => {
				const binding = this.#heads.get(signatures[index] ?? '')
				return binding !== undefined && matchesHeadLabels(question, binding[1].labels)
					? [[id, question, binding[0], binding[1]]]
					: []
			},
		)
		const answered = new Set(bound.map(([id]) => id))
		const refusals: Readonly<Record<string, Refusal>> = Object.fromEntries(
			questions
				.filter(([id]) => !answered.has(id))
				.map(([id, question]) => [id, { missing: collectQuestionKeys(question) }]),
		)
		const refused: JudgeResult = {
			model,
			answers: {},
			...(Object.keys(refusals).length > 0 ? { refusals } : {}),
		}
		const depths = Array.from(new Set(bound.map(([, , , record]) => record.depth))).toSorted(
			(one, two) => one - two,
		)
		const log: JudgeResult[] = []
		for (const depth of depths) {
			if (signal.aborted) throw new JudgeAbortError(buildJudgeResult(model, [refused, ...log]))
			const feature = await this.#embed(tokens, depth, signal, [refused, ...log])
			log.push({
				model,
				answers: Object.fromEntries(
					bound
						.filter(([, , , record]) => record.depth === depth)
						.map(([id, question, head, record]) => [
							id,
							buildHeadAnswer(question, record.labels, head.predict(feature)),
						]),
				),
			})
		}
		return buildJudgeResult(model, [refused, ...log])
	}

	// Encodes the state's text, refusing a state past the limit, by its bytes before encoding and by
	// its tokens after, and text the tokenizer cannot encode.
	#encode(state: string): readonly number[] {
		const { limit, tokenizer } = this.#backbone
		if (!matchesTokenBound(tokenizer, state, limit)) {
			throw new JudgeError(
				'QUESTION',
				`judge error: the state holds more than ${limit * tokenizer.span} UTF-8 bytes, so it encodes to more than ${limit} tokens of at most ${tokenizer.span} bytes each; the judge reads 1 to ${limit}`,
				{ context: { limit, span: tokenizer.span } },
			)
		}
		const tokens = this.#tokenize(state)
		if (tokens.length === 0 || tokens.length > limit) {
			throw new JudgeError(
				'QUESTION',
				`judge error: the state encodes to ${tokens.length} tokens; the judge reads 1 to ${limit}`,
				{ context: { tokens: tokens.length, limit } },
			)
		}
		return tokens
	}

	#tokenize(state: string): readonly number[] {
		try {
			return this.#backbone.tokenizer.encode(state)
		} catch (error) {
			throw new JudgeError('QUESTION', 'judge error: the tokenizer cannot encode the state', {
				cause: error,
			})
		}
	}

	// Embeds the state at one depth, turning a cancel into a JudgeAbortError carrying what finished.
	async #embed(
		tokens: readonly number[],
		depth: number,
		signal: AbortSignal,
		finished: readonly JudgeResult[],
	): Promise<Float32Array> {
		try {
			return await this.#backbone.embed(tokens, depth, signal)
		} catch (error) {
			if (!signal.aborted) throw error
			const cancelled = isLearnError(error) && error.code === 'ABORT'
			throw new JudgeAbortError(
				buildJudgeResult(this.#model, finished),
				cancelled ? undefined : { cause: error },
			)
		}
	}
}
