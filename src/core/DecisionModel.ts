import type {
	DecisionModelCallOptions,
	DecisionModelProposalResult,
	DecisionModelReaderFunction,
	DecisionModelReaderResult,
	DecisionModelEventMap,
	DecisionModelInterface,
	DecisionModelOptions,
	DecisionModelResult,
	DecisionModelSelection,
} from './types.js'
import type { EmitterInterface } from '@orkestrel/emitter'
import type { JSONRecord, ObjectShape } from '@orkestrel/contract'
import type {
	Ambiguity,
	Entity,
	ExtractorInterface,
	NumberRefusals,
	Recipe,
} from '@orkestrel/interpret'
import type { ProgramInterface } from '@orkestrel/program'
import type { Subject } from '@orkestrel/reason'
import {
	attempt,
	cloneJSONRecord,
	compileSchema,
	createContract,
	GUARD_DEPTH_LIMIT,
	isArray,
	isError,
	matchesJSONDepth,
	literalShape,
	objectShape,
	parseJSON,
	preview,
} from '@orkestrel/contract'
import { Emitter } from '@orkestrel/emitter'
import {
	compileEntities,
	createClarifier,
	createExtractor,
	createGenerator,
	createInterpretContext,
	createNormalizer,
	createNarrator,
	DEFAULT_INTERPRET_FLOOR,
	findUnclaimedNumbers,
	findFieldDescription,
	INTERPRET_TEXT_LIMIT,
	isInterpretError,
	matchRecipe,
	scanNumbers,
} from '@orkestrel/interpret'
import { buildProgramDefinition, createProgram, projectProgramResult } from '@orkestrel/program'
import { compileDecisionModelProposal, compileDecisionModelRecipe } from './compilers.js'
import {
	buildDecisionModelQuestions,
	buildDecisionModelReasons,
	scanDecisionModelProposal,
} from './helpers.js'
import { DECISION_MODEL_CHOICE_PROMPT, DECISION_MODEL_READER_PROMPT } from './constants.js'
import { decisionModelResultContract } from './contracts.js'
import { DecisionModelError } from './errors.js'
import { isDecisionModelSignal } from './validators.js'

/**
 * Composes interpretation, optional host proposals, and declared decision rules.
 * @throws Thrown when recipes cannot define a valid decision model.
 * @example
 * const model = new DecisionModel({ recipes: [recipe] })
 * await model.decide('loan: amount 50000, income 120000, years 3')
 * model.destroy()
 */
export class DecisionModel implements DecisionModelInterface {
	readonly #extractor: ExtractorInterface
	readonly #programs = new Map<string, ProgramInterface>()
	readonly #recipes: readonly Recipe[]
	readonly #emitter: Emitter<DecisionModelEventMap>
	readonly #reader: DecisionModelReaderFunction | undefined

	constructor(options: DecisionModelOptions) {
		const emitter = attempt(() => {
			const { on, error } = options
			return new Emitter<DecisionModelEventMap>({
				...(on === undefined ? {} : { on }),
				...(error === undefined ? {} : { error }),
			})
		})
		if (!emitter.success) throw new DecisionModelError('The model options could not be read.')
		this.#emitter = emitter.value
		try {
			this.#reader = options.reader
			if (!isArray(options?.recipes) || options.recipes.length === 0)
				throw new DecisionModelError('Declare at least one recipe in a recipes array.')
			const recipes = options.recipes.map(compileDecisionModelRecipe)
			if (recipes.some((recipe) => recipe.id === 'none'))
				throw new DecisionModelError('The recipe id "none" is reserved.')
			if (new Set(recipes.map((recipe) => recipe.id)).size !== recipes.length)
				throw new DecisionModelError('Recipe ids must be unique.')
			this.#recipes = recipes
			for (const recipe of options.recipes) {
				this.#programs.set(
					recipe.id,
					createProgram(
						buildProgramDefinition(recipe.id, recipe.name, recipe.qualification, recipe.rating, {
							shape: recipe.shape,
							authority: recipe.authority,
						}),
					),
				)
			}
			this.#extractor = createExtractor({
				actions: {},
				domains: Object.fromEntries(options.recipes.map((recipe) => [recipe.id, recipe.words])),
			})
		} catch (error) {
			for (const program of this.#programs.values()) program.destroy()
			this.#emitter.destroy()
			throw new DecisionModelError(isError(error) ? error.message : 'Invalid model recipes.')
		}
	}

	get emitter(): EmitterInterface<DecisionModelEventMap> {
		return this.#emitter
	}

	/** Resolves a message to a decision, questions, or refusal reasons. */
	async decide(
		message: unknown,
		selection?: DecisionModelSelection,
		options?: DecisionModelCallOptions,
	): Promise<DecisionModelResult> {
		const read = attempt(() => {
			const signal = options?.signal
			if (signal !== undefined && !isDecisionModelSignal(signal)) throw new Error('Invalid signal')
			return signal
		})
		if (!read.success)
			return this.#record({
				...this.#refuse('', ['options.signal must be an AbortSignal.']),
				fault: { code: 'SIGNAL' },
			})
		const signal = read.value
		signal?.throwIfAborted()
		if (this.#emitter.destroyed)
			return this.#record(this.#refuse('', ['The model has been destroyed.']))
		try {
			const result = this.#record(await this.#decide(message, selection, signal))
			signal?.throwIfAborted()
			this.#emitter.emit('decide', result)
			return result
		} catch (error) {
			signal?.throwIfAborted()
			const result = this.#record(
				isInterpretError(error) && error.code === 'TEXT_LIMIT'
					? {
							...this.#refuse('', [
								`A message must not exceed ${INTERPRET_TEXT_LIMIT} characters.`,
							]),
							fault: { code: 'TEXT_LIMIT' },
						}
					: this.#refuse('', ['The message or selection could not be read.']),
			)
			this.#emitter.emit('decide', result)
			return result
		}
	}

	/** Rebuilds an asked result using validated answers and the original message. */
	async answer(
		held: unknown,
		answers: unknown,
		options?: DecisionModelCallOptions,
	): Promise<DecisionModelResult> {
		const read = attempt(() => {
			const signal = options?.signal
			if (signal !== undefined && !isDecisionModelSignal(signal)) throw new Error('Invalid signal')
			return signal
		})
		if (!read.success)
			return this.#record({
				...this.#refuse('', ['options.signal must be an AbortSignal.']),
				fault: { code: 'SIGNAL' },
			})
		const signal = read.value
		signal?.throwIfAborted()
		if (this.#emitter.destroyed)
			return this.#record(this.#refuse('', ['The model has been destroyed.']))
		try {
			const result = this.#record(await this.#answer(held, answers, signal))
			signal?.throwIfAborted()
			this.#emitter.emit('answer', result)
			return result
		} catch (error) {
			signal?.throwIfAborted()
			const result = this.#record(
				isInterpretError(error) && error.code === 'TEXT_LIMIT'
					? {
							...this.#refuse('', [
								`A message must not exceed ${INTERPRET_TEXT_LIMIT} characters.`,
							]),
							fault: { code: 'TEXT_LIMIT' },
						}
					: this.#refuse('', ['The held result or answers could not be read.']),
			)
			this.#emitter.emit('answer', result)
			return result
		}
	}

	/** Releases program and observer resources. */
	destroy(): void {
		for (const program of this.#programs.values()) program.destroy()
		this.#emitter.destroy()
	}

	async #decide(
		message: unknown,
		selection?: DecisionModelSelection,
		signal?: AbortSignal,
	): Promise<DecisionModelResult> {
		if (typeof message !== 'string') return this.#refuse('', ['A message must be text.'])
		if (message.length > INTERPRET_TEXT_LIMIT)
			return {
				...this.#refuse('', [`A message must not exceed ${INTERPRET_TEXT_LIMIT} characters.`]),
				fault: { code: 'TEXT_LIMIT' },
			}
		if (selection !== undefined) {
			const chosen = cloneJSONRecord(selection)
			if (chosen.recipe === 'none')
				return {
					...this.#refuse(message, ['None of the available recipes applies.']),
					fault: { code: 'NO_RECIPE' },
				}
			const recipe = this.#recipes.find((candidate) => candidate.id === chosen.recipe)
			return recipe === undefined
				? this.#refuse(message, [
						'The selected recipe does not exist. Choose a declared recipe id or none.',
					])
				: this.#read(message, recipe, {}, signal)
		}
		const normalized = createNormalizer().normalize(message).text
		const { intent } = this.#extractor.extract(normalized)
		const recipe = matchRecipe(intent, this.#recipes, DEFAULT_INTERPRET_FLOOR)
		if (this.#reader === undefined)
			return recipe === undefined ? this.#choose(message) : this.#read(message, recipe, {}, signal)
		const choice = await this.#propose(
			DECISION_MODEL_CHOICE_PROMPT,
			`Requests:\n${this.#recipes.map((candidate) => `- ${candidate.id}: ${candidate.name} (${candidate.mappings.map((mapping) => mapping.entity).join(', ')})`).join('\n')}\n\nMessage: ${message}`,
			objectShape({
				recipe: literalShape([...this.#recipes.map((candidate) => candidate.id), 'none']),
			}),
			signal,
		)
		if (choice.status === 'failed')
			return recipe === undefined
				? { ...this.#choose(message), reader: { ...choice, fields: [] } }
				: this.#read(message, recipe, {}, signal, choice)
		if (recipe === undefined || choice.value.recipe !== recipe.id)
			return { ...this.#choose(message), reader: { status: 'read', fields: [] } }
		return this.#read(message, recipe, {}, signal)
	}

	async #answer(
		held: unknown,
		answers: unknown,
		signal?: AbortSignal,
	): Promise<DecisionModelResult> {
		const snapshot = cloneJSONRecord(held)
		if (
			!decisionModelResultContract.is(snapshot) ||
			snapshot.status !== 'asked' ||
			typeof snapshot.message !== 'string'
		)
			return this.#refuse('', ['Expected an asked result with a selected recipe.'])
		if (snapshot.message.length > INTERPRET_TEXT_LIMIT)
			return {
				...this.#refuse('', [`A message must not exceed ${INTERPRET_TEXT_LIMIT} characters.`]),
				fault: { code: 'TEXT_LIMIT' },
			}
		if (typeof snapshot.recipe !== 'string')
			return this.#refuse(snapshot.message, [
				'Choose a recipe by calling decide(message, { recipe: id }).',
			])
		const recipe = this.#recipes.find((candidate) => candidate.id === snapshot.recipe)
		if (recipe === undefined)
			return this.#refuse(snapshot.message, ['The selected recipe does not exist.'])
		const merged = {
			...cloneJSONRecord(snapshot.answers),
			...cloneJSONRecord(answers),
		}
		if (!matchesJSONDepth(merged))
			return this.#refuse(snapshot.message, [
				`Answers must not exceed the JSON depth limit of ${GUARD_DEPTH_LIMIT}.`,
			])
		return this.#read(snapshot.message, recipe, merged, signal)
	}

	async #read(
		message: string,
		recipe: Recipe,
		answers: JSONRecord,
		signal?: AbortSignal,
		prior?: DecisionModelProposalResult,
	): Promise<DecisionModelResult> {
		const shape = recipe.shape
		if (shape.category !== 'object')
			return this.#refuse(message, ['The recipe needs an object shape.'])
		const unknown = Object.keys(answers).filter(
			(name) => !recipe.mappings.some((mapping) => mapping.entity === name),
		)
		if (unknown.length > 0)
			return this.#refuse(
				message,
				unknown.map(
					(name) => `Answer field ${JSON.stringify(name.slice(0, 120))} is not declared.`,
				),
			)
		const normalized = createNormalizer().normalize(message).text
		const numbers = scanNumbers(normalized)
		const { entities: assigned, refusals } = compileEntities(
			numbers,
			recipe.mappings,
			normalized,
			recipe.shape,
		)
		const proposal =
			prior ??
			(this.#reader === undefined
				? undefined
				: await this.#propose(
						DECISION_MODEL_READER_PROMPT,
						`Request: ${recipe.name}\n\nFields:\n${Object.keys(shape.properties)
							.map((key) => {
								const description = findFieldDescription(recipe.shape, key)
								return description === undefined ? `- ${key}` : `- ${key}: ${description}`
							})
							.join('\n')}\n\nMessage: ${message}`,
						compileDecisionModelProposal(shape),
						signal,
					))
		const fields =
			proposal?.status === 'read'
				? scanDecisionModelProposal(shape, proposal.value, numbers, assigned, answers, refusals)
				: []
		const proposed: readonly Entity[] =
			proposal?.status === 'read'
				? fields.flatMap((field): Entity[] => {
						const value = proposal.value[field.field]
						return field.failures.length > 0 ||
							Object.hasOwn(answers, field.field) ||
							typeof value !== 'number'
							? []
							: [
									{
										name: field.field,
										value,
										provenance: { category: 'proposed', detail: 'reader' },
										confidence: 1,
									},
								]
					})
				: []
		const reader: DecisionModelReaderResult | undefined =
			proposal === undefined
				? undefined
				: proposal.status === 'failed'
					? { ...proposal, fields: [] }
					: { status: 'read', fields }
		const entities = [
			...assigned.filter(
				(entity) =>
					!Object.hasOwn(answers, entity.name) &&
					!proposed.some((candidate) => candidate.name === entity.name),
			),
			...proposed,
			...Object.entries(answers).map(([name, value]): Entity => ({
				name,
				value,
				provenance: { category: 'subject' },
				confidence: 1,
			})),
		]
		const context = createInterpretContext()
		try {
			const clarified = createClarifier().clarify(
				entities,
				recipe,
				context,
				{ domain: recipe.domain, confidence: 1 },
				proposal?.status === 'read' ? [] : findUnclaimedNumbers(numbers, assigned),
			)
			const questions = clarified.ambiguities.filter(
				(question) =>
					question.fault !== undefined ||
					typeof question.field !== 'string' ||
					!Object.hasOwn(answers, question.field),
			)
			const failures = fields.filter((field) => field.failures.length > 0)
			const open: readonly Ambiguity[] = [
				...questions.filter(
					(question) => !failures.some((field) => field.field === question.field),
				),
				...failures.map((field) => ({
					field: field.field,
					question:
						findFieldDescription(recipe.shape, field.field) ??
						createNarrator().line('ambiguity.entity', { entity: field.field }),
					candidates: [],
					required: true,
				})),
			]
			const subject =
				open.length === 0
					? createGenerator().generate(clarified.entities, recipe).subject
					: undefined
			const result = this.#complete(
				message,
				recipe.id,
				answers,
				clarified.entities,
				open,
				subject,
				refusals,
				normalized,
			)
			return reader === undefined ? result : { ...result, reader }
		} finally {
			context.destroy()
		}
	}

	#complete(
		message: string,
		recipe: string,
		answers: JSONRecord,
		basis: readonly Entity[],
		questions: readonly Ambiguity[],
		subject: Subject | undefined,
		refusals: NumberRefusals | undefined,
		normalized: string,
	): DecisionModelResult {
		if (questions.length > 0)
			return {
				status: 'asked',
				...(refusals === undefined ? {} : { refusals, normalized }),
				message,
				recipe,
				answers,
				basis,
				questions,
				reasons: questions.map((question) => question.question),
			}
		const program = this.#programs.get(recipe)
		if (program === undefined || subject === undefined)
			return {
				...this.#refuse(message, ['No subject was produced.']),
				...(refusals === undefined ? {} : { refusals, normalized }),
			}
		const result = program.execute(subject)
		const projected = projectProgramResult(result)
		const reasons = buildDecisionModelReasons(result)
		if (projected === undefined)
			return {
				...this.#refuse(message, ['The program result could not cross JSON.']),
				...(refusals === undefined ? {} : { refusals, normalized }),
			}
		const selected = this.#recipes.find((candidate) => candidate.id === recipe)
		if (
			selected !== undefined &&
			result.faults.length > 0 &&
			result.faults.every((fault) =>
				selected.mappings.some(
					(mapping) =>
						mapping.field === (typeof fault.path === 'string' ? fault.path : fault.path[0]),
				),
			)
		) {
			return {
				status: 'asked',
				message,
				recipe,
				answers,
				basis,
				questions: buildDecisionModelQuestions(selected, result.faults),
				...(refusals === undefined ? {} : { refusals, normalized }),
				reasons: buildDecisionModelReasons(result, result.faults),
				result: projected,
			}
		}
		if (!result.success || result.decision === undefined)
			return {
				...this.#refuse(message, reasons),
				...(refusals === undefined ? {} : { refusals, normalized }),
				recipe,
				answers,
				basis,
				result: projected,
			}
		return {
			status: 'decided',
			...(this.#reader === undefined || refusals === undefined ? {} : { refusals, normalized }),
			message,
			recipe,
			answers,
			basis,
			questions: [],
			reasons,
			decision: result.decision,
			result: projected,
		}
	}

	// Owns one asynchronous host boundary, including listener cleanup and strict reply admission.
	async #propose(
		system: string,
		user: string,
		shape: ObjectShape,
		signal?: AbortSignal,
	): Promise<DecisionModelProposalResult> {
		const cleanup = new AbortController()
		try {
			signal?.throwIfAborted()
			const contract = createContract(shape)
			const schema = compileSchema(shape)
			const reply = await new Promise<unknown>((resolve, reject) => {
				signal?.addEventListener('abort', () => reject(signal.reason), {
					once: true,
					signal: cleanup.signal,
				})
				Promise.resolve()
					.then(() => {
						signal?.throwIfAborted()
						return this.#reader?.({
							system,
							user,
							schema,
							...(signal === undefined ? {} : { signal }),
						})
					})
					.then(resolve, reject)
			})
			signal?.throwIfAborted()
			if (typeof reply !== 'string' || reply.length > INTERPRET_TEXT_LIMIT)
				return {
					status: 'failed',
					reason: preview('The reader reply must be text within the interpretation limit.'),
				}
			const value = parseJSON(reply)
			if (!matchesJSONDepth(value) || !contract.is(value))
				return {
					status: 'failed',
					reason: preview('The reader reply does not satisfy the proposal contract.'),
				}
			return { status: 'read', value: cloneJSONRecord(value) }
		} catch (error) {
			signal?.throwIfAborted()
			const message = attempt(() => (isError(error) ? error.message : error))
			return { status: 'failed', reason: preview(message.success ? message.value : error) }
		} finally {
			cleanup.abort()
		}
	}

	// Accounts for early exits where a supplied reader had no valid request to read.
	#record(result: DecisionModelResult): DecisionModelResult {
		return this.#reader === undefined || result.reader !== undefined
			? result
			: {
					...result,
					reader: {
						status: 'failed',
						reason: preview('The reader was not invoked for this result.'),
						fields: [],
					},
				}
	}

	#refuse(message: string, reasons: readonly string[]): DecisionModelResult {
		return { status: 'undecided', message, answers: {}, basis: [], questions: [], reasons }
	}

	#choose(message: string): DecisionModelResult {
		const candidates = [
			...this.#recipes.map((recipe) => `${recipe.id}: ${recipe.name}`),
			'none: None of these',
		]
		return {
			status: 'asked',
			message,
			answers: {},
			basis: [],
			reasons: ['Choose a declared recipe, or none.'],
			questions: [
				{
					field: 'recipe',
					question: `Which request applies? ${candidates.join('; ')}`,
					candidates: [...this.#recipes.map((recipe) => recipe.id), 'none'],
					required: true,
				},
			],
		}
	}
}
