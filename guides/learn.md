# Decisions

> Environment-agnostic TypeScript decisions from declared shapes and rules.

A decision model reads a message against an explicitly authored recipe. It returns a decision and its basis, questions about missing or invalid inputs, or reasons it could not decide. The public import is `@orkestrel/learn`. The package remains unpublished.

The recipe declares its vocabulary, input shape, eligibility rules, rulings, rating, and authority. The model derives field anchors and the family's execution definitions; it supplies no domain rules. It runs without a language-model reader and makes no claim of training or calibrated probabilities.

## Declare an equipment loan

This recipe requires two years in business, refers low income for review, and requires collateral when a large loan reaches the security rule. Its total is the requested amount, with an explicit authority limit.

```ts
import { numberShape, objectShape, optionalShape } from '@orkestrel/contract'
import { createAtom } from '@orkestrel/reason'
import { createRecipe, createReferral, createRestriction } from '@orkestrel/learn'

const recipe = createRecipe({
	id: 'loan',
	name: 'Equipment loan',
	words: ['loan'],
	shape: objectShape({
		amount: numberShape({ min: 1 }),
		income: numberShape({ min: 0 }),
		years: numberShape({ min: 0, description: 'How many years has the business operated?' }),
		collateral: optionalShape(numberShape({ min: 0 })),
	}),
	rules: [
		createRestriction(
			'history',
			[createAtom('years', 'below', 2)],
			'Two years in business are required.',
		),
		createReferral('review', [createAtom('income', 'below', 10000)], 'Low income needs review.'),
		createRestriction(
			'security',
			[createAtom('amount', 'above', 100000), createAtom('collateral', 'below', 10000)],
			'A large loan needs collateral.',
		),
	],
	total: 'amount',
	limit: 2000000,
})
```

The declaration compiles to the same full recipe the model accepts. It derives rule references and machine conclusions; it does not infer business policy. Declare a finite numeric limit, or `null` for no limit. Omitting the limit refuses creation. A total must name a declared numeric field that cannot be null or absent; an optional numeric field needs a valid default. Duplicate rule ids and declared or read fields using the reserved conclusion prefix refuse creation. Shape, vocabulary, and family-definition validation remain in force.

The shorthand provides restriction and referral rules only. For a condition, multiple rating factors, several lines, or an authority limit on another field, construct a full `DecisionModelRecipe` with the family builders. No additional shorthand is implied. Generated conclusions and a disabled cap remain technical evidence in `result`; they do not supply reasons, basis values, or question text. Messages retain the family's `{{field}}` interpolation.

`total` names the number the limit applies to, for one message, and past it the result is `undecided` with a sentence stating the limit. A restriction that is met denies, and a referral that is met returns the decision `submitted`. When no rule is met, the request is approved.

All of a rule's premises must hold, and `above` and `below` are strict. A rule that reaches an optional field no one stated asks for it, rather than counting it as false or as zero, so the loan above asks for `collateral` on a large amount. A rule that never reaches it asks nothing, so a small loan decides without it.

## Decide an equipment loan

Pass the preceding recipe to a model and answer the questions it returns.

```ts
import { createDecisionModel } from '@orkestrel/learn'

const model = createDecisionModel({ recipes: [recipe] })
try {
	const decided = await model.decide('loan: amount 50000, income 120000, years 3')
	const asked = await model.decide('loan: amount 50000, income 120000')
	const answered = await model.answer(asked, { years: 3 })
	const undecided = await model.decide('a different request', { recipe: 'none' })
	console.log(decided.status, decided.decision) // decided approved
	console.log(asked.status, asked.questions[0]?.field) // asked years
	console.log(answered.status, answered.decision) // decided approved
	console.log(undecided.status) // undecided
} finally {
	model.destroy()
}
```

## Results and answers

`status` is `decided`, `asked`, or `undecided`. A decided result carries `decision`, `reasons`, and `basis`; the decision is approved, denied, or submitted. An asked result also carries the values and provenance read so far in `basis`, so a host can show them beside its questions. An undecided result supplies reasons instead of a decision. These states are outcomes, not confidence scores.

An asked result survives JSON transport through `decisionModelResultContract`. Pass it to `answer` with a record of field values. Earlier answers persist; an answer to any declared field also acts as a correction. A validated answer closes doubts about that field. Values that fail the shape keep their fault questions. An undeclared field produces an explicit refusal. Answers deeper than the contract's JSON depth limit are refused. Editing the held result's basis or adding a subject does not change the next read: the model rebuilds from the message, recipe, and answers.

When no recipe matches, the model asks which recipe applies. Its `candidates` are recipe ids plus `none`; the question text includes their names. Call `decide(message, { recipe: id })` with a candidate verbatim to select it, or select `none` to decline. An unknown id is refused. Calling `answer` on a recipe question returns undecided with directions to call `decide` instead. The id `none` is reserved.

Automatic selection uses the extractor and recipe matcher, then follows the same field-reading stages as explicit selection and answers. Each read has a fresh context, so separate messages do not carry values into each other. No interpretation history or formatted prompt is retained.

The model asks for an optional field when a reached program rule reports that it needs it, including beside an ineligible outcome. A fault rooted outside the recipe's declared inputs yields undecided. A field description supplies the question text where declared; the family narrator supplies the fallback.

Reasons preserve the author's messages for met findings and authority limits. Conditional approvals state their condition, and an input question states the unread finding where available. An authority limit, an unrated outcome, or a non-input execution failure returns undecided with reasons. Detailed program evidence and execution traces remain in `result`.

When a read refuses numbers, an asked or undecided result carries interpret's optional `refusals` record with the numeric occurrences and their reasons. Its `items` are bounded, and `omitted` counts the remaining occurrences. A decided result, or a result produced before reading, carries no record. Answers read the original message again, so an answered field can remain in a later asked result's record; a held record is never used as input. The record adds no questions, reasons, or basis values and changes no decision.

The record's `start` and `end` address normalized text, obtained with `createNormalizer().normalize(message).text`, rather than the original message. A logged JSON result and the person's answer form a labelled example; the package stores and sends nothing.

Both operations return promises. Unreadable message, selection, held-result, or answer data resolves to refusal reasons. Messages longer than interpret's `INTERPRET_TEXT_LIMIT`, measured in UTF-16 units, return `undecided` with an empty message and a sentence naming the limit. This applies to automatic selection, explicit selection, and held messages passed to `answer`; messages exactly at the limit read normally. Invalid recipes throw `DecisionModelError` at construction. Recipe words must be usable single tokens; aliases must name declared fields without assigning the same alias to different fields. A recipe requires qualification, a nonempty rating, and an authority. Observe completed operations through `emitter` or the `on` creation hooks; call `destroy` when finished.

## Surface

The following table is checked against the core declarations and their doc blocks:

| Name                               | Kind      | Signature                                                                                                               | Summary                                                                                  |
| ---------------------------------- | --------- | ----------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `DECISION_MODEL_STATUSES`          | const     | `readonly ["decided", "asked", "undecided"]`                                                                            | Lists the outcomes a decision model can return.                                          |
| `DecisionModelStatus`              | type      | `(typeof DECISION_MODEL_STATUSES)[number]`                                                                              | Names the decision, clarification, or refusal outcome.                                   |
| `buildDecisionModelReasons`        | function  | `(result: ProgramResult, faults?: readonly AuditFault[]) => readonly string[]`                                          | Describes the findings and authority limits that explain a program outcome.              |
| `DecisionModel`                    | class     | `new (options: DecisionModelOptions) => DecisionModelInterface`                                                         | Composes message interpretation and decision rules without a language model.             |
| `DecisionModelEventMap`            | type      | `{ readonly decide: readonly [result: DecisionModelResult]; readonly answer: readonly [result: DecisionModelResult]; }` | Names the completed model operations observers can receive.                              |
| `DecisionModelInterface`           | interface | `{ emitter, decide(), answer(), destroy() }`                                                                            | Defines message decisions and validated continuations without a reader.                  |
| `DECISION_MODEL_ERROR_BRAND`       | const     | `unique symbol`                                                                                                         | Identifies model errors across installed copies and module formats.                      |
| `DecisionModelError`               | class     | `new (message: string) => DecisionModelError`                                                                           | Reports an invalid decision recipe before a model accepts messages.                      |
| `DecisionModelOptions`             | interface | `{ recipes, on?, error? }`                                                                                              | Configures the decisions available to one model.                                         |
| `DecisionModelRecipe`              | interface | `{ id, name, words, aliases?, shape, qualification, rating, authority }`                                                | Declares a decision's vocabulary, subject, rules, rating, and authority.                 |
| `DecisionModelResult`              | interface | `{ status, message, recipe?, answers, basis, refusals?, questions, reasons, decision?, result? }`                       | Carries a decision, questions, or reasons no decision could be made.                     |
| `DecisionModelSelection`           | interface | `{ recipe }`                                                                                                            | Selects a recipe explicitly, with `none` declining every recipe.                         |
| `buildDecisionModelQuestions`      | function  | `(recipe: Recipe, faults: readonly AuditFault[]) => readonly Ambiguity[]`                                               | Converts reached subject faults into questions using the recipe's field descriptions.    |
| `compileDecisionModelRecipe`       | function  | `(recipe: DecisionModelRecipe) => Recipe`                                                                               | Derives interpretation fields from the decision's shape and explicit vocabulary.         |
| `createDecisionModel`              | function  | `(options: DecisionModelOptions) => DecisionModelInterface`                                                             | Creates a model from explicitly authored decision recipes.                               |
| `isDecisionModelError`             | function  | `(value: unknown) => value is DecisionModelError`                                                                       | Checks whether an error carries the model definition error contract across copies.       |
| `decisionModelResultContract`      | const     | `ContractInterface<unknown>`                                                                                            | Validates a model result after JSON transport without trusting its evidence as input.    |
| `decisionModelResultShape`         | const     | `ContractShape`                                                                                                         | Describes the JSON decision result, including its replay inputs and evidence.            |
| `DecisionModelRecipeInput`         | interface | `{ id, name, words, aliases?, shape, rules, total, limit }`                                                             | Declares a decision with one rated field and an explicit authority limit.                |
| `DecisionModelRule`                | interface | `{ id, premises, effect, message }`                                                                                     | Declares a restriction or referral with its premises and authored message.               |
| `DECISION_MODEL_CONCLUSION_PREFIX` | const     | `"@learn:rule:"`                                                                                                        | Names the reserved prefix for compiled rule conclusions.                                 |
| `createRecipe`                     | function  | `(input: DecisionModelRecipeInput) => DecisionModelRecipe`                                                              | Creates a validated decision recipe from rules, one rated field, and an explicit limit.  |
| `createRestriction`                | function  | `(id: string, premises: readonly Expression[], message: string) => DecisionModelRule`                                   | Creates a restriction from its premises and authored message.                            |
| `createReferral`                   | function  | `(id: string, premises: readonly Expression[], message: string) => DecisionModelRule`                                   | Creates a referral from its premises and authored message.                               |
| `compileRecipeDefinition`          | function  | `(input: DecisionModelRecipeInput) => DecisionModelRecipe`                                                              | Compiles an authoring declaration into qualification, rating, and authority definitions. |

## Methods

The model implements the following interface. Readonly data properties appear in the surface table.

#### `DecisionModelInterface`

| Name      | Summary                                                                    |
| --------- | -------------------------------------------------------------------------- |
| `decide`  | Resolves a message to a decision, questions, or refusal reasons.           |
| `answer`  | Rebuilds an asked result using validated answers and the original message. |
| `destroy` | Releases program and observer resources.                                   |

## Tests

The following proofs cover the decision model and its result contract:

- [Guide examples and parity](../tests/guides.test.ts) compare exports, signatures, summaries, methods, the README pitch, and the equipment-loan example.
- [Decision model tests](../tests/src/core/DecisionModel.test.ts) exercise decisions, questions, validated continuations, and refusals.
- [Model compiler tests](../tests/src/core/compilers.test.ts) exercise recipe validation and interpretation fields.
- [Model factory tests](../tests/src/core/factories.test.ts) exercise construction and definition errors.
- [Model question and reason helpers](../tests/src/core/helpers.test.ts) check reached faults and program findings.
- [Result shape tests](../tests/src/core/shapers.test.ts) and [result contract tests](../tests/src/core/contracts.test.ts) exercise transported results.
- [Model integration tests](../tests/src/core/integration.test.ts) execute the equipment-loan example.

## See also

See the [guide index](README.md) for the directory map and continuation plan. See [AGENTS.md](../AGENTS.md) for the convention authority.
