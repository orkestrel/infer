// Builds what an alias lane sees: each recipe's id, name, and domain, and each field's name and entity name. Nothing else.
import { mkdirSync, writeFileSync } from 'node:fs'
import * as r1 from '../r1/recipes.mjs'
import * as cells from '../cells/recipes.mjs'

mkdirSync('tmp/t1/lanes', { recursive: true })
const input = [...r1.RECIPES, ...cells.RECIPES].map((recipe) => ({
	id: recipe.id,
	name: recipe.name,
	domain: recipe.domain,
	fields: recipe.mappings.map((mapping) => ({ field: mapping.field, entity: mapping.entity })),
}))
writeFileSync('tmp/t1/lanes/input.json', JSON.stringify(input, null, 1))
console.log(`recipes ${input.length}, fields ${input.reduce((sum, recipe) => sum + recipe.fields.length, 0)}`)
