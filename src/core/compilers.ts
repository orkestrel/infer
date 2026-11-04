import type { Recipe } from '@orkestrel/interpret'
import type { DecisionModelRecipe } from './types.js'
import { arrayOf, cloneJSONRecord, isError, isRecord, isString } from '@orkestrel/contract'
import { isRecipe, tokenize } from '@orkestrel/interpret'
import { isQualificationDefinition } from '@orkestrel/qualifier'
import { isRatingDefinition } from '@orkestrel/rater'
import { isContractShape, isLogicalDefinition, scanShape } from '@orkestrel/reason'
import { DecisionModelError, isDecisionModelError } from './errors.js'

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
