import type { Recipe } from '@orkestrel/interpret'
import type { ModelRecipe } from './types.js'
import { cloneJSONRecord } from '@orkestrel/contract'
import { isRecipe } from '@orkestrel/interpret'
import { ModelError } from './errors.js'

/**
 * Derives interpretation fields from the decision's shape and explicit vocabulary.
 * @throws Thrown when no qualification pass exists or the derived recipe is invalid.
 * @example
 * compileModelRecipe(recipe).domain === recipe.id // true
 */
export function compileModelRecipe(recipe: ModelRecipe): Recipe {
	const definition = recipe.qualification.passes[0]
	if (definition === undefined) throw new ModelError('A model recipe needs a qualification pass.')
	const compiled = cloneJSONRecord({
		id: recipe.id,
		name: recipe.name,
		domain: recipe.id,
		intents: [],
		shape: recipe.shape,
		computations: [],
		definition,
		mappings: Object.keys(recipe.shape.properties).map((field) => ({
			entity: field,
			field,
			aliases: [field, ...(recipe.aliases?.[field] ?? [])],
		})),
	})
	if (!isRecipe(compiled)) throw new ModelError('The derived interpretation recipe is invalid.')
	return compiled
}
