import type { OptionFieldsFor } from '@orkestrel/contract'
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
	InferJudgeOptions,
	ScoreResult,
} from '../types.js'
import {
	defaultOption,
	isArray,
	isBoolean,
	isObject,
	isString,
	lazyOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import {
	buildJudgeResult,
	collectQuestionKeys,
	JudgeAbortError,
	JudgeError,
} from '@orkestrel/agent'
import { INFER_JUDGE_NAME, INFER_MODEL_PREFIX } from '../constants.js'
import { InferError, isInferError } from '../errors.js'
import {
	admitJudgeRequest,
	buildHeadAnswer,
	computeMasses,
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
 * question no head binds enters `refusals` under its id with every candidate key missing unless
 * `readout` is `true`, in which case candidate-answer log-likelihood scoring through the backbone's
 * `score` seam answers it; a question whose bound head's labels are not its candidate keys always
 * enters `refusals`. The backbone then embeds the state once per depth the bound heads read,
 * shallowest first, and each head's distribution becomes its question's answer. A `BackbonePool` as
 * the `backbone` serves concurrent asks, each embed on one leased backbone.
 * `model` is `INFER_MODEL_PREFIX` followed by the base digest and the head digests in ascending
 * order, joined by `+`; when a non-zero-scale adapter is bound on the backbone, it appends
 * `+${adapter.digest}` (and `@${adapter.scale}` when `adapter.scale !== 1`, with no `>` or `#`),
 * so `Classifier` never reuses cached judgments across swapped adapters.
 *
 * `ask` throws a `JudgeError` coded `QUESTION` before inference for a request `admitJudgeRequest`
 * refuses, a state the tokenizer cannot encode, and a state that encodes to more tokens than the
 * backbone's `limit`. A state of more than `limit` times the tokenizer's `span` UTF-8 bytes refuses
 * before it is encoded, as `matchesTokenBound` reads it, since no encoding of it fits. On a cancel through its signal it throws a `JudgeAbortError` whose `partial`
 * holds the refusals and the answers of every depth that finished. A backbone or head failure
 * rejects with its `InferError`. Construction refuses a head fitted on another base or reading a
 * depth past the backbone's layers, and two heads that answer one signature, with the `BINDING`
 * code.
 *
 * @example
 * ```ts
 * const judge = new InferJudge({ backbone, heads: [category, correction] })
 * const result = await judge.ask({ state: 'user: Refund my order', questions }, signal)
 * ```
 */
export class InferJudge implements JudgeInterface {
	readonly #id: string
	readonly #name: string
	readonly #model: string
	readonly #backbone: BackboneInterface
	readonly #heads: ReadonlyMap<Digest, readonly [head: HeadInterface, record: HeadRecord]>
	readonly #readout: boolean

	/**
	 * Creates a judge over a backbone, optional fitted heads, and optional constrained candidate
	 * readout over `backbone.score`.
	 *
	 * @param options - The judge's id, name, backbone, heads, and readout switch
	 */
	constructor(options: InferJudgeOptions) {
		const resolved = resolveOptions(
			options,
			{
				id: lazyOption(isString, () => crypto.randomUUID()),
				name: defaultOption(isString, INFER_JUDGE_NAME),
				backbone: requiredOption(
					(value): value is BackboneInterface =>
						isObject(value) && 'architecture' in value && 'digest' in value && 'tokenizer' in value,
				),
				heads: defaultOption((value): value is readonly HeadInterface[] => isArray(value), []),
				readout: defaultOption(isBoolean, false),
			} satisfies OptionFieldsFor<InferJudgeOptions>,
			{
				door: 'InferJudge',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'InferJudge')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
			},
		)
		const { backbone } = resolved
		const heads = resolved.heads.map((head): readonly [HeadInterface, HeadRecord, Digest] => [
			head,
			head.record,
			head.digest,
		])
		const unbound = heads.find(
			([, record]) =>
				record.base !== backbone.digest || record.depth > backbone.architecture.layers,
		)
		if (unbound !== undefined) {
			throw new InferError(
				`The head ${quoteFaultText(unbound[2])} does not fit the backbone: it was fitted on the base ${quoteFaultText(unbound[1].base)} at depth ${unbound[1].depth}, and the backbone is the base ${quoteFaultText(backbone.digest)} with ${backbone.architecture.layers} layers.`,
				{ code: 'BINDING', context: { head: unbound[2] } },
			)
		}
		const bindings = new Map(
			heads.map(([head, record]) => [record.signature, [head, record] as const]),
		)
		if (bindings.size !== heads.length) {
			throw new InferError('Two heads answer one question signature; a signature binds one head.', {
				code: 'BINDING',
			})
		}
		this.#id = resolved.id
		this.#name = resolved.name
		this.#model = `${INFER_MODEL_PREFIX}${[
			backbone.digest,
			...heads.map(([, , digest]) => digest).toSorted(),
		].join('+')}`
		this.#backbone = backbone
		this.#heads = bindings
		this.#readout = resolved.readout
	}

	get id(): string {
		return this.#id
	}

	get name(): string {
		return this.#name
	}

	get model(): string {
		const adapter = this.#backbone.adapter
		if (adapter === undefined || adapter.scale === 0) return this.#model
		const suffix = adapter.scale === 1 ? adapter.digest : `${adapter.digest}@${adapter.scale}`
		return `${this.#model}+${suffix}`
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
		const unbound = questions.filter(([id]) => !answered.has(id))
		const plans = this.#readout
			? unbound.map(([id, question]) => this.#planReadout(id, state, question))
			: []
		const refusals: Readonly<Record<string, Refusal>> = this.#readout
			? {}
			: Object.fromEntries(
					unbound.map(([id, question]) => [id, { missing: collectQuestionKeys(question) }]),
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
		for (const [id, question, keys, prompt, candidates] of plans) {
			if (signal.aborted) throw new JudgeAbortError(buildJudgeResult(model, [refused, ...log]))
			const scores = new Float64Array(candidates.length)
			for (let index = 0; index < candidates.length; index += 1) {
				if (signal.aborted) throw new JudgeAbortError(buildJudgeResult(model, [refused, ...log]))
				const candidate = candidates[index] ?? []
				const reading = await this.#score([...prompt, ...candidate], prompt.length, signal, [
					refused,
					...log,
				])
				scores[index] = reading.logprobs.reduce((sum, value) => sum + value, 0)
			}
			const masses = computeMasses(scores, this.#backbone.strict)
			const total = masses.reduce((sum, mass) => sum + mass, 0)
			const probabilities = Array.from(masses, (mass) => mass / total)
			log.push({
				model,
				answers: {
					[id]: buildHeadAnswer(question, keys, probabilities),
				},
			})
		}
		return buildJudgeResult(model, [refused, ...log])
	}

	// Prepares and bounds the prompt and candidate token sequences for one constrained readout question.
	#planReadout(
		id: string,
		state: string,
		question: JudgeQuestion,
	): readonly [
		id: string,
		question: JudgeQuestion,
		keys: readonly string[],
		prompt: readonly number[],
		candidates: ReadonlyArray<readonly number[]>,
	] {
		const { limit } = this.#backbone
		const keys = collectQuestionKeys(question)
		const instructions =
			question.instructions === undefined
				? undefined
				: typeof question.instructions === 'string'
					? question.instructions
					: JSON.stringify(question.instructions)
		const promptText =
			instructions === undefined ? `${state}\nAnswer:` : `${state}\n${instructions}\nAnswer:`
		const prompt = this.#tokenize(promptText)
		const prefix = this.#tokenize('')
		const candidates = keys.map((key) => {
			const encoded = this.#tokenize(` ${key}`)
			const stripped = prefix.length === 1 && encoded[0] === prefix[0] ? encoded.slice(1) : encoded
			const total = prompt.length + stripped.length
			if (prompt.length === 0 || stripped.length === 0 || total > limit) {
				throw new JudgeError(
					'QUESTION',
					`judge error: constrained readout for ${id} encodes to ${total} tokens; the judge reads 1 to ${limit}`,
					{ context: { question: id, tokens: total, limit } },
				)
			}
			return stripped
		})
		return [id, question, keys, prompt, candidates]
	}

	// Scores one candidate continuation through backbone.score, translating aborts into JudgeAbortError.
	async #score(
		sequence: readonly number[],
		prompt: number,
		signal: AbortSignal,
		finished: readonly JudgeResult[],
	): Promise<ScoreResult> {
		if (this.#backbone.score === undefined) {
			throw new InferError(
				'The infer judge readout needs a backbone that supports score; use a backbone whose forward implements score, such as the default KernelForward.',
				{ code: 'UNSUPPORTED' },
			)
		}
		try {
			return await this.#backbone.score(sequence, { prompt, signal })
		} catch (error) {
			if (!signal.aborted) throw error
			const cancelled = isInferError(error) && error.code === 'ABORT'
			throw new JudgeAbortError(
				buildJudgeResult(this.#model, finished),
				cancelled ? undefined : { cause: error },
			)
		}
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
			const cancelled = isInferError(error) && error.code === 'ABORT'
			throw new JudgeAbortError(
				buildJudgeResult(this.#model, finished),
				cancelled ? undefined : { cause: error },
			)
		}
	}
}
