import type { Recipe } from '@orkestrel/interpret'
import type { DecisionModelRecipe, DecisionModelRecipeInput } from './types.js'
import type { ObjectShape } from '@orkestrel/contract'
import { createQualificationDefinition, createRuling } from '@orkestrel/qualifier'
import { buildLineDefinition, buildRatingDefinition } from '@orkestrel/rater'
import {
	createAtom,
	createFactorGroup,
	createFieldFactor,
	createLogicalDefinition,
	createQuantitativeDefinition,
	createRule,
} from '@orkestrel/reason'
import { DECISION_MODEL_CONCLUSION_PREFIX } from './constants.js'
import {
	arrayOf,
	cloneJSONRecord,
	isError,
	isRecord,
	isString,
	nullableShape,
	objectShape,
} from '@orkestrel/contract'
import { isRecipe, tokenize } from '@orkestrel/interpret'
import { isQualificationDefinition } from '@orkestrel/qualifier'
import { isRatingDefinition } from '@orkestrel/rater'
import { isContractShape, isLogicalDefinition, scanShape } from '@orkestrel/reason'
import { DecisionModelError, isDecisionModelError } from './errors.js'

/**
 * Makes every recipe field required and nullable in the reader's proposal.
 * @example Compile a proposal shape
 * ```ts
 * import { createContract, numberShape, objectShape } from '@orkestrel/contract'
 * import { compileDecisionModelProposal } from '@orkestrel/learn'
 *
 * const shape = objectShape({ amount: numberShape() })
 * createContract(compileDecisionModelProposal(shape)).is({ amount: null }) // true
 * ```
 */
export function compileDecisionModelProposal(shape: ObjectShape): ObjectShape {
	return objectShape(
		Object.fromEntries(
			Object.entries(shape.properties).map(([key, field]) => [
				key,
				nullableShape(field.category === 'optional' ? field.inner : field),
			]),
		),
	)
}

/**
 * Compiles an authoring declaration into qualification, rating, and authority definitions.
 * @remarks Use createRecipe to validate the declaration at creation.
 * @example
 * compileRecipeDefinition(input).authority.id // 'authority'
 */
export function compileRecipeDefinition(input: DecisionModelRecipeInput): DecisionModelRecipe {
	return {
		id: input.id,
		name: input.name,
		words: input.words,
		...(input.aliases === undefined ? {} : { aliases: input.aliases }),
		shape: input.shape,
		qualification: createQualificationDefinition(
			'eligibility',
			input.name,
			[
				createLogicalDefinition(
					'gates',
					input.name,
					input.rules.map((rule) =>
						createRule(
							rule.id,
							rule.premises,
							createAtom(DECISION_MODEL_CONCLUSION_PREFIX + rule.id, 'equals', true),
						),
					),
				),
			],
			{
				rulings: input.rules.map((rule) =>
					createRuling(rule.id, 'gates', rule.id, rule.effect, { message: rule.message }),
				),
			},
		),
		rating: buildRatingDefinition('rating', input.name, [
			buildLineDefinition(
				input.total,
				input.total,
				createQuantitativeDefinition(input.total, input.total, [
					createFactorGroup(input.total, 'sum', [createFieldFactor(input.total, input.total)]),
				]),
			),
		]),
		authority: createLogicalDefinition('authority', input.name, [
			createRule(
				'cap',
				[
					createAtom(['outcome', 'rated'], 'equals', true),
					...(input.limit === 'none'
						? []
						: [createAtom(['outcome', 'total'], 'above', input.limit)]),
				],
				createAtom('capped', 'equals', true),
				input.limit === 'none'
					? { enabled: false }
					: { description: `The ${input.total} is above the limit of ${input.limit}.` },
			),
		]),
	}
}

/**
 * Derives interpretation fields from the decision's shape and explicit vocabulary.
 * @throws Thrown when vocabulary, shape, qualification, rating, or authority cannot define a decision.
 * @example
 * compileDecisionModelRecipe(recipe).domain === recipe.id // true
 */
export function compileDecisionModelRecipe(recipe: DecisionModelRecipe): Recipe {
	try {
		if (!isRecord(recipe)) throw new DecisionModelError('Declare a recipe object.')
		if (
			!arrayOf(isString)(recipe.words) ||
			recipe.words.length === 0 ||
			recipe.words.some((word) => {
				const tokens = tokenize(word)
				return (
					tokens.length !== 1 ||
					tokens[0] !== word.toLowerCase() ||
					!/[a-z0-9]/.test(word.toLowerCase())
				)
			})
		)
			throw new DecisionModelError(
				'Recipe words must be a nonempty array of single tokens that can match a message.',
			)
		if (!isContractShape(recipe.shape) || recipe.shape.category !== 'object')
			throw new DecisionModelError('A model recipe needs an object shape.')
		if (
			!isQualificationDefinition(recipe.qualification) ||
			recipe.qualification.passes.length === 0
		)
			throw new DecisionModelError('A model recipe needs a qualification pass.')
		if (!isRatingDefinition(recipe.rating) || recipe.rating.lines.length === 0)
			throw new DecisionModelError('A model recipe needs a rating with at least one line.')
		if (!isLogicalDefinition(recipe.authority))
			throw new DecisionModelError('A model recipe needs a logical authority.')
		const aliases = recipe.aliases
		if (aliases !== undefined) {
			if (!isRecord(aliases) || !Object.values(aliases).every(arrayOf(isString)))
				throw new DecisionModelError('Recipe aliases must map fields to arrays of strings.')
			const unknown = Object.keys(aliases).filter(
				(field) => !Object.hasOwn(recipe.shape.properties, field),
			)
			if (unknown.length > 0)
				throw new DecisionModelError(
					`Alias fields are not declared: ${unknown.map((field) => JSON.stringify(field.slice(0, 120))).join(', ')}.`,
				)
		}
		const mappings = Object.keys(recipe.shape.properties).map((field) => ({
			entity: field,
			field,
			aliases: [
				field,
				...(aliases !== undefined && Object.hasOwn(aliases, field) ? (aliases[field] ?? []) : []),
			],
		}))
		const anchors = mappings.flatMap((mapping) =>
			mapping.aliases.map((alias) => ({
				field: mapping.field,
				tokens: tokenize(alias).join(' '),
			})),
		)
		if (anchors.some((anchor) => !/[a-z0-9]/.test(anchor.tokens)))
			throw new DecisionModelError('Each field alias must contain a readable token.')
		if (
			anchors.some((anchor) =>
				anchors.some((other) => other.field !== anchor.field && other.tokens === anchor.tokens),
			)
		)
			throw new DecisionModelError('An alias must name only one field.')
		const faults = scanShape(recipe.shape)
		if (faults.length > 0) throw new DecisionModelError(faults.join('; '))
		const compiled = cloneJSONRecord({
			id: recipe.id,
			name: recipe.name,
			domain: recipe.id,
			intents: [],
			shape: recipe.shape,
			computations: [],
			definition: recipe.qualification.passes[0],
			mappings,
		})
		if (!isRecipe(compiled))
			throw new DecisionModelError('The derived interpretation recipe is invalid.')
		return compiled
	} catch (error) {
		if (isDecisionModelError(error)) throw error
		throw new DecisionModelError(
			isError(error)
				? `The model recipe could not be compiled: ${error.message}`
				: 'The model recipe could not be compiled.',
		)
	}
}
