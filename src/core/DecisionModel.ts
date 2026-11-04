import type {
	DecisionModelEventMap,
	DecisionModelInterface,
	DecisionModelOptions,
	DecisionModelResult,
	DecisionModelSelection,
} from './types.js'
import type { EmitterInterface } from '@orkestrel/emitter'
import type { JSONRecord } from '@orkestrel/contract'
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
	GUARD_DEPTH_LIMIT,
	isArray,
	isError,
	matchesJSONDepth,
} from '@orkestrel/contract'
import { Emitter } from '@orkestrel/emitter'
import {
	compileEntities,
	createClarifier,
	createExtractor,
	createGenerator,
	createInterpretContext,
	createNormalizer,
	DEFAULT_INTERPRET_FLOOR,
	findUnclaimedNumbers,
	INTERPRET_TEXT_LIMIT,
	matchRecipe,
	scanNumbers,
} from '@orkestrel/interpret'
import { buildProgramDefinition, createProgram, projectProgramResult } from '@orkestrel/program'
import { compileDecisionModelRecipe } from './compilers.js'
import { buildDecisionModelQuestions, buildDecisionModelReasons } from './helpers.js'
import { decisionModelResultContract } from './contracts.js'
import { DecisionModelError } from './errors.js'

/**
 * Composes message interpretation and decision rules without a language model.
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
	async decide(message: unknown, selection?: DecisionModelSelection): Promise<DecisionModelResult> {
		if (this.#emitter.destroyed) return this.#refuse('', ['The model has been destroyed.'])
		const outcome = attempt(() => this.#decide(message, selection))
		const result = outcome.success
			? outcome.value
			: this.#refuse('', ['The message or selection could not be read.'])
		this.#emitter.emit('decide', result)
		return result
	}

	/** Rebuilds an asked result using validated answers and the original message. */
	async answer(held: unknown, answers: unknown): Promise<DecisionModelResult> {
		if (this.#emitter.destroyed) return this.#refuse('', ['The model has been destroyed.'])
		const outcome = attempt(() => this.#answer(held, answers))
		const result = outcome.success
			? outcome.value
			: this.#refuse('', ['The held result or answers could not be read.'])
		this.#emitter.emit('answer', result)
		return result
	}

	/** Releases interpretation, program, and observer resources. */
	destroy(): void {
		for (const program of this.#programs.values()) program.destroy()
		this.#emitter.destroy()
	}

	#decide(message: unknown, selection?: DecisionModelSelection): DecisionModelResult {
		if (typeof message !== 'string') return this.#refuse('', ['A message must be text.'])
		if (message.length > INTERPRET_TEXT_LIMIT)
			return this.#refuse('', [`A message must not exceed ${INTERPRET_TEXT_LIMIT} characters.`])
		if (selection !== undefined) {
			const chosen = cloneJSONRecord(selection)
			if (chosen.recipe === 'none')
				return this.#refuse(message, ['None of the available recipes applies.'])
			const recipe = this.#recipes.find((candidate) => candidate.id === chosen.recipe)
			return recipe === undefined
				? this.#refuse(message, [
						'The selected recipe does not exist. Choose a declared recipe id or none.',
					])
				: this.#read(message, recipe, {})
		}
		const normalized = createNormalizer().normalize(message).text
		const { intent } = this.#extractor.extract(normalized)
		const recipe = matchRecipe(intent, this.#recipes, DEFAULT_INTERPRET_FLOOR)
		return recipe === undefined ? this.#choose(message) : this.#read(message, recipe, {})
	}

	#answer(held: unknown, answers: unknown): DecisionModelResult {
		const snapshot = cloneJSONRecord(held)
		if (
			!decisionModelResultContract.is(snapshot) ||
			snapshot.status !== 'asked' ||
			typeof snapshot.message !== 'string'
		)
			return this.#refuse('', ['Expected an asked result with a selected recipe.'])
		if (snapshot.message.length > INTERPRET_TEXT_LIMIT)
			return this.#refuse('', [`A message must not exceed ${INTERPRET_TEXT_LIMIT} characters.`])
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
		return this.#read(snapshot.message, recipe, merged)
	}

	#read(message: string, recipe: Recipe, answers: JSONRecord): DecisionModelResult {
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
		const entities = [
			...assigned.filter((entity) => !Object.hasOwn(answers, entity.name)),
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
				findUnclaimedNumbers(numbers, assigned),
			)
			const open = clarified.ambiguities.filter(
				(question) =>
					question.fault !== undefined ||
					typeof question.field !== 'string' ||
					!Object.hasOwn(answers, question.field),
			)
			const subject =
				open.length === 0
					? createGenerator().generate(clarified.entities, recipe).subject
					: undefined
			return this.#complete(
				message,
				recipe.id,
				answers,
				clarified.entities,
				open,
				subject,
				refusals,
			)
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
	): DecisionModelResult {
		if (questions.length > 0)
			return {
				status: 'asked',
				...(refusals === undefined ? {} : { refusals }),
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
				...(refusals === undefined ? {} : { refusals }),
			}
		const result = program.execute(subject)
		const projected = projectProgramResult(result)
		const reasons = buildDecisionModelReasons(result)
		if (projected === undefined)
			return {
				...this.#refuse(message, ['The program result could not cross JSON.']),
				...(refusals === undefined ? {} : { refusals }),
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
				...(refusals === undefined ? {} : { refusals }),
				reasons: buildDecisionModelReasons(result, result.faults),
				result: projected,
			}
		}
		if (!result.success || result.decision === undefined)
			return {
				...this.#refuse(message, reasons),
				...(refusals === undefined ? {} : { refusals }),
				recipe,
				answers,
				basis,
				result: projected,
			}
		return {
			status: 'decided',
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
