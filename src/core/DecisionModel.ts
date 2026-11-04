import type {
	DecisionModelEventMap,
	DecisionModelInterface,
	ModelOptions,
	ModelResult,
	ModelSelection,
} from './types.js'
import type { EmitterInterface } from '@orkestrel/emitter'
import type { JSONRecord } from '@orkestrel/contract'
import type { Ambiguity, Entity, InterpretInterface, Recipe } from '@orkestrel/interpret'
import type { ProgramInterface } from '@orkestrel/program'
import type { Subject } from '@orkestrel/reason'
import { attempt, cloneJSONRecord, isError } from '@orkestrel/contract'
import { Emitter } from '@orkestrel/emitter'
import {
	assignEntities,
	createClarifier,
	createExtractor,
	createGenerator,
	createInterpret,
	createInterpretContext,
	createNormalizer,
	findUnclaimedNumbers,
	scanNumbers,
} from '@orkestrel/interpret'
import {
	buildProgramDefinition,
	createProgram,
	isInputFault,
	projectProgramResult,
} from '@orkestrel/program'
import { describeFault } from '@orkestrel/reason'
import { compileModelRecipe } from './compilers.js'
import { buildModelQuestions } from './helpers.js'
import { modelResultContract } from './contracts.js'
import { ModelError } from './errors.js'

/**
 * Composes message interpretation and decision rules without a language model.
 * @throws Thrown when recipes cannot define a valid decision model.
 * @example
 * const model = new DecisionModel({ recipes: [recipe] })
 * await model.decide('loan: amount 50000, income 120000, years 3')
 * model.destroy()
 */
export class DecisionModel implements DecisionModelInterface {
	readonly #interpret: InterpretInterface
	readonly #programs = new Map<string, ProgramInterface>()
	readonly #recipes: readonly Recipe[]
	readonly #emitter: Emitter<DecisionModelEventMap>

	constructor(options: ModelOptions) {
		const emitter = attempt(() => new Emitter<DecisionModelEventMap>(options))
		if (!emitter.success) throw new ModelError('The model options could not be read.')
		this.#emitter = emitter.value
		try {
			if (options.recipes.length === 0) throw new ModelError('Declare at least one recipe.')
			if (options.recipes.some((recipe) => recipe.id === 'none'))
				throw new ModelError('The recipe id "none" is reserved.')
			if (new Set(options.recipes.map((recipe) => recipe.id)).size !== options.recipes.length)
				throw new ModelError('Recipe ids must be unique.')
			const recipes = options.recipes.map(compileModelRecipe)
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
			this.#interpret = createInterpret({
				recipes,
				extractor: createExtractor({
					actions: {},
					domains: Object.fromEntries(options.recipes.map((recipe) => [recipe.id, recipe.words])),
				}),
			})
		} catch (error) {
			for (const program of this.#programs.values()) program.destroy()
			this.#emitter.destroy()
			throw new ModelError(isError(error) ? error.message : 'Invalid model recipes.')
		}
	}

	get emitter(): EmitterInterface<DecisionModelEventMap> {
		return this.#emitter
	}

	/** Resolves a message to a decision, questions, or refusal reasons. */
	async decide(message: unknown, selection?: ModelSelection): Promise<ModelResult> {
		if (this.#emitter.destroyed) return this.#refuse('', ['The model has been destroyed.'])
		const outcome = attempt(() => this.#decide(message, selection))
		const result = outcome.success
			? outcome.value
			: this.#refuse('', ['The message or selection could not be read.'])
		this.#emitter.emit('decide', result)
		return result
	}

	/** Rebuilds an asked result using validated answers and the original message. */
	async answer(held: unknown, answers: unknown): Promise<ModelResult> {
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
		this.#interpret.destroy()
		for (const program of this.#programs.values()) program.destroy()
		this.#emitter.destroy()
	}

	#decide(message: unknown, selection?: ModelSelection): ModelResult {
		if (typeof message !== 'string') return this.#refuse('', ['A message must be text.'])
		if (selection !== undefined) {
			const chosen = cloneJSONRecord(selection)
			if (chosen.recipe === 'none')
				return this.#refuse(message, ['None of the available recipes applies.'])
			const recipe = this.#recipes.find((candidate) => candidate.id === chosen.recipe)
			return recipe === undefined ? this.#choose(message) : this.#read(message, recipe, {})
		}
		const interpreted = this.#interpret.interpret(message)
		if (interpreted.failures.some((failure) => failure.code === 'NO_RECIPE'))
			return this.#choose(message)
		if (interpreted.recipe === undefined || interpreted.failures.length > 0)
			return this.#refuse(
				message,
				interpreted.failures.map((failure) => failure.code),
			)
		return this.#complete(
			message,
			interpreted.recipe,
			{},
			interpreted.entities,
			interpreted.ambiguities,
			interpreted.subject,
		)
	}

	#answer(held: unknown, answers: unknown): ModelResult {
		const snapshot = cloneJSONRecord(held)
		if (
			!modelResultContract.is(snapshot) ||
			snapshot.status !== 'asked' ||
			typeof snapshot.message !== 'string' ||
			typeof snapshot.recipe !== 'string'
		)
			return this.#refuse('', ['Expected an asked result with a selected recipe.'])
		const recipe = this.#recipes.find((candidate) => candidate.id === snapshot.recipe)
		if (recipe === undefined)
			return this.#refuse(snapshot.message, ['The selected recipe does not exist.'])
		return this.#read(snapshot.message, recipe, {
			...cloneJSONRecord(snapshot.answers),
			...cloneJSONRecord(answers),
		})
	}

	#read(message: string, recipe: Recipe, answers: JSONRecord): ModelResult {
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
		const assigned = assignEntities(numbers, recipe.mappings, normalized, recipe.shape)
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
			const subject =
				clarified.ambiguities.length === 0
					? createGenerator().generate(clarified.entities, recipe).subject
					: undefined
			return this.#complete(
				message,
				recipe.id,
				answers,
				clarified.entities,
				clarified.ambiguities,
				subject,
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
	): ModelResult {
		if (questions.length > 0)
			return { status: 'asked', message, recipe, answers, basis, questions, reasons: [] }
		const program = this.#programs.get(recipe)
		if (program === undefined || subject === undefined)
			return this.#refuse(message, ['No subject was produced.'])
		const result = program.execute(subject)
		const projected = projectProgramResult(result)
		if (projected === undefined)
			return this.#refuse(message, ['The program result could not cross JSON.'])
		const selected = this.#recipes.find((candidate) => candidate.id === recipe)
		if (
			selected !== undefined &&
			result.status === 'incomplete' &&
			result.faults.length > 0 &&
			result.faults.every(isInputFault) &&
			result.errors.every((error) =>
				result.faults.some((fault) => error.endsWith(describeFault(fault))),
			)
		) {
			return {
				status: 'asked',
				message,
				recipe,
				answers,
				basis,
				questions: buildModelQuestions(selected, result.faults),
				reasons: result.errors,
				result: projected,
			}
		}
		if (!result.success || result.decision === undefined)
			return {
				...this.#refuse(
					message,
					result.errors.length > 0 ? result.errors : ['The authority produced no decision.'],
				),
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
			reasons: [`Decision: ${result.decision}.`, ...result.trace],
			decision: result.decision,
			result: projected,
		}
	}

	#refuse(message: string, reasons: readonly string[]): ModelResult {
		return { status: 'undecided', message, answers: {}, basis: [], questions: [], reasons }
	}

	#choose(message: string): ModelResult {
		const candidates = [
			...this.#recipes.map((recipe) => `${recipe.id}: ${recipe.name}`),
			'none: None of these',
		]
		return {
			status: 'asked',
			message,
			answers: {},
			basis: [],
			reasons: [],
			questions: [
				{
					field: 'recipe',
					question: `Which request applies? ${candidates.join('; ')}`,
					candidates,
					required: true,
				},
			],
		}
	}
}
