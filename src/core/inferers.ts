import type { DecisionModelRecord, DecisionModelVocabulary } from './types.js'
import { attempt, cloneJSONRecord, describeFaults, isArray } from '@orkestrel/contract'
import { createNormalizer, INTERPRET_TEXT_LIMIT, scanNumbers, tokenize } from '@orkestrel/interpret'
import { DECISION_MODEL_WORD_PATTERN } from './constants.js'
import { decisionModelRecordContract } from './contracts.js'
import { DecisionModelError } from './errors.js'
import { compareDecisionModelSupport, scanDecisionModelNeighbors } from './helpers.js'

/**
 * Counts the evidence kept records hold for and against each recipe's candidate words and field aliases.
 * @remarks
 * Counts are for a person to read and adopt from, and nothing here changes a recipe.
 * @throws Thrown when the list or a record is invalid, naming the record.
 * @example Read candidates from kept records
 * ```ts
 * import { inferDecisionModelVocabulary } from '@orkestrel/learn'
 *
 * const [booking] = inferDecisionModelVocabulary([
 * 	{ message: 'a table for 5', recipe: 'booking', fields: { party: 5 } },
 * 	{ message: 'a table for 2', recipe: 'booking', fields: { party: 2 } },
 * 	{ message: 'cancel my table for 4', recipe: 'booking', fields: { party: 4 } },
 * 	{ message: 'room for 3 person', recipe: 'hotel', fields: { guests: 3 } },
 * 	{ message: 'what time do you open' },
 * ])
 * booking?.own // 3
 * booking?.others // 2
 * booking?.words.find((word) => word.text === 'table') // { text: 'table', support: 3, contradiction: 0 }
 * booking?.words.find((word) => word.text === 'cancel') // { text: 'cancel', support: 1, contradiction: 0 }
 * booking?.aliases.party?.[0] // { text: 'for', support: 3, contradiction: 0, elsewhere: 1 }
 * booking?.aliases.party?.[1] // { text: 'table for', support: 3, contradiction: 0, elsewhere: 0 }
 * ```
 */
export function inferDecisionModelVocabulary(
	records: readonly DecisionModelRecord[],
): readonly DecisionModelVocabulary[] {
	if (!isArray(records))
		throw new DecisionModelError('Declare records as an array of { message, recipe?, fields? }.')
	const normalizer = createNormalizer()
	// A caller's list can throw on any read or report any length, so its length is read once and
	// checked, and it and each member are read behind the boundary.
	const listed = attempt(() => {
		const size = records.length
		return Number.isInteger(size) && size >= 0
			? Array.from({ length: size }, (_member, index) => attempt(() => records[index]))
			: undefined
	})
	if (!listed.success || listed.value === undefined)
		throw new DecisionModelError('Declare records as an array of { message, recipe?, fields? }.')
	const reads = listed.value.map((member, index) => {
		const owned = member.success ? attempt(() => cloneJSONRecord(member.value)) : member
		if (!owned.success)
			throw new DecisionModelError(
				`Record ${index} must be JSON data shaped { message, recipe?, fields? }.`,
			)
		if (!decisionModelRecordContract.is(owned.value))
			throw new DecisionModelError(
				`Record ${index} is invalid. ${describeFaults(decisionModelRecordContract.audit(owned.value), decisionModelRecordContract.schema)}`,
			)
		const { message, recipe, fields = {} } = owned.value
		const text = normalizer.normalize(message).text
		if (text.length > INTERPRET_TEXT_LIMIT)
			throw new DecisionModelError(
				`Record ${index} has a message that must not exceed ${INTERPRET_TEXT_LIMIT} characters.`,
			)
		return {
			recipe: recipe === 'none' ? undefined : recipe,
			fields,
			words: [...new Set(tokenize(text))].filter((word) => DECISION_MODEL_WORD_PATTERN.test(word)),
			neighbors: scanDecisionModelNeighbors(text),
			stated: new Set(
				scanNumbers(text).flatMap((number) =>
					number.unreadable === undefined && number.value !== undefined ? [number.value] : [],
				),
			),
		}
	})
	const words = Map.groupBy(
		reads.flatMap((read) => read.words),
		(word) => word,
	)
	const neighbors = Map.groupBy(
		reads.flatMap((read) => read.neighbors),
		(neighbor) => neighbor.text,
	)
	return [...Map.groupBy(reads, (read) => read.recipe)]
		.flatMap(([recipe, own]) => {
			if (recipe === undefined) return []
			const ownNeighbors = Map.groupBy(
				own.flatMap((read) => read.neighbors),
				(neighbor) => neighbor.text,
			)
			// A value that isn't a number, or that the message doesn't state, says nothing about any candidate here.
			const known = own.flatMap((read) =>
				Object.entries(read.fields).flatMap(([field, value]) =>
					typeof value === 'number' && read.stated.has(value)
						? [{ field, value, neighbors: read.neighbors }]
						: [],
				),
			)
			return [
				{
					recipe,
					own: own.length,
					others: reads.length - own.length,
					words: [
						...Map.groupBy(
							own.flatMap((read) => read.words),
							(word) => word,
						),
					]
						.map(([text, group]) => ({
							text,
							support: group.length,
							contradiction: (words.get(text)?.length ?? 0) - group.length,
						}))
						.toSorted(compareDecisionModelSupport),
					aliases: Object.fromEntries(
						[...Map.groupBy(known, (entry) => entry.field)]
							.toSorted(([left], [right]) => (left < right ? -1 : 1))
							.map(([field, entries]) => {
								const name = tokenize(field).join(' ')
								const occurrences = entries.flatMap((entry) =>
									entry.neighbors.map((neighbor) => ({
										text: neighbor.text,
										held: neighbor.value === entry.value,
									})),
								)
								return [
									field,
									[...Map.groupBy(occurrences, (occurrence) => occurrence.text)]
										.flatMap(([text, group]) => {
											const support = group.filter((occurrence) => occurrence.held).length
											return support === 0 || text === name
												? []
												: [
														{
															text,
															support,
															contradiction: group.length - support,
															elsewhere:
																(neighbors.get(text)?.length ?? 0) -
																(ownNeighbors.get(text)?.length ?? 0),
														},
													]
										})
										.toSorted(compareDecisionModelSupport),
								] as const
							}),
					),
				},
			]
		})
		.toSorted((left, right) => (left.recipe < right.recipe ? -1 : 1))
}
