# Decisions

> Environment-agnostic TypeScript decisions from declared shapes and rules.

A decision model reads a message against an explicitly authored recipe. It returns a decision and its basis, questions about missing or invalid inputs, or reasons it could not decide. The public import is `@orkestrel/learn`. The package remains unpublished.

The recipe declares its vocabulary, input shape, eligibility rules, rulings, rating, and authority. The model derives field anchors and the family's execution definitions; it supplies no domain rules. With no reader supplied, interpretation reads alone. An optional asynchronous host function proposes values through the same calls. The package takes no provider dependency and makes no claim of training or calibrated probabilities.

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

The declaration compiles to the same full recipe the model accepts. It derives rule references and machine conclusions; it does not infer business policy. Declare a finite numeric limit, or `'none'` for no limit. A `null` limit refuses creation. Omitting the limit refuses creation. A total must name a declared numeric field that cannot be null or absent; an optional numeric field needs a valid default. Duplicate rule ids and declared or read fields using the reserved conclusion prefix refuse creation. Shape, vocabulary, and family-definition validation remain in force.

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

A message about a different request can name a recipe's words: "I need to cancel my table for 5" names `table`, the word of a `booking` recipe. Declare the other request as its own recipe with its own words, such as `cancel`. The model then sees two recipes named and asks which applies instead of deciding. No other declaration is needed. A message naming only `cancel` goes to the cancellation recipe.

```ts
import { createDecisionModel, createRecipe, createRestriction } from '@orkestrel/learn'
import { numberShape, objectShape } from '@orkestrel/contract'
import { createAtom } from '@orkestrel/reason'

const model = createDecisionModel({
	recipes: [
		createRecipe({
			id: 'booking',
			name: 'Table booking',
			words: ['table'],
			shape: objectShape({ party: numberShape({ min: 1 }) }),
			rules: [
				createRestriction(
					'size',
					[createAtom('party', 'above', 12)],
					'A party above 12 needs a private room.',
				),
			],
			total: 'party',
			limit: 'none',
		}),
		createRecipe({
			id: 'cancellation',
			name: 'Booking cancellation',
			words: ['cancel'],
			shape: objectShape({ party: numberShape({ min: 1 }) }),
			rules: [
				createRestriction(
					'size',
					[createAtom('party', 'above', 12)],
					'A party above 12 needs a staff member.',
				),
			],
			total: 'party',
			limit: 'none',
		}),
	],
})
const crossed = await model.decide('I need to cancel my table for 5')
crossed.status // 'asked', with a recipe question whose candidates are booking, cancellation, and none
const cancelled = await model.decide('cancel: party 5')
cancelled.recipe // 'cancellation'
```

Automatic selection uses the extractor and recipe matcher, then follows the same field-reading stages as explicit selection and answers. Each read has a fresh context, so separate messages do not carry values into each other. No interpretation history or formatted prompt is retained.

The model asks for an optional field when a reached program rule reports that it needs it, including beside an ineligible outcome. A fault rooted outside the recipe's declared inputs yields undecided. A field description supplies the question text where declared; the family narrator supplies the fallback.

Reasons preserve the author's messages for met findings and authority limits. Conditional approvals state their condition, and an input question states the unread finding where available. An authority limit, an unrated outcome, or a non-input execution failure returns undecided with reasons. Detailed program evidence and execution traces remain in `result`.

When a read refuses numbers, an asked or undecided result carries interpret's optional `refusals` record with the numeric occurrences and their reasons. With a reader supplied, decided results carry it too. Its `items` are bounded, and `omitted` counts the remaining occurrences. A no-reader decided result, or a result produced before reading, carries no record. Answers read the original message again, so an answered field can remain in a later result's record; a held record is never used as input.

The record's `start` and `end` address the accompanying `normalized` text. Slice that string to locate an occurrence. Both `normalized` and `refusals` are absent when there is no refusal record. A logged JSON result and the person's answer form a labelled example; the package stores and sends nothing.

Both operations return promises. Unreadable message, selection, held-result, or answer data resolves to refusal reasons. A non-signal `options.signal`, including an unreadable getter, resolves to `undecided` with `fault.code` of `SIGNAL`. Caller cancellation is the exception: `decide(message, selection, { signal })` and `answer(held, answers, { signal })` reject with the signal's reason, including before the host starts or while it never settles. An aborted call emits no completed operation. Aborting after completion does not change its result. There is no package timeout. A host reader that never settles without a signal leaves the operation pending; its lifetime belongs to the host.

Messages whose original or normalized text exceeds interpret's `INTERPRET_TEXT_LIMIT`, measured in UTF-16 units, return `undecided` with an empty message, a sentence naming the limit, and `fault: { code: 'TEXT_LIMIT' }`. This applies to automatic selection, explicit selection, and held messages passed to `answer`; messages whose original and normalized text stay within the limit read normally. Explicit `decide(message, { recipe: 'none' })` returns `undecided` with `fault: { code: 'NO_RECIPE' }` and the unchanged reason "None of the available recipes applies." An automatic recipe question, including a reader proposing `none`, remains `asked` without that code. Apart from these refusals and an invalid signal, the coded record is absent. Invalid recipes throw `DecisionModelError` at construction. Recipe words must be usable single tokens; aliases must name declared fields without assigning the same alias to different fields. A recipe requires qualification, a nonempty rating, and an authority. Observe completed operations through `emitter` or the `on` creation hooks; call `destroy` when finished.

## Supply a reader

The host function receives `system`, `user`, `schema`, and the caller's optional `signal`, and returns JSON text. Its provider and any cache belong to the host. This deterministic function illustrates the boundary without calling a provider; use the equipment-loan recipe above.

```ts
import { createDecisionModel } from '@orkestrel/learn'

const model = createDecisionModel({
	recipes: [recipe],
	reader: async () => '{"amount":50000,"income":120000,"years":3,"collateral":null}',
})
try {
	const result = await model.decide('loan: amount 50000, income 120000, years 3', {
		recipe: 'loan',
	})
	console.log(result.decision, result.reader?.status) // approved read
	console.log(result.basis.find((entity) => entity.name === 'amount')?.provenance.category) // proposed
} finally {
	model.destroy()
}
```

Explicit selection skips the choice call. Otherwise the reader sees each recipe's id, name, and field list; its choice must agree with the interpreter's recipe. Disagreement or no interpreted recipe asks which request applies, including none. A failed choice falls back to interpretation without making a fill call.

A fill lists the recipe name, each field and its description, and the message. The schema requires every field and makes each nullable, including optional fields. Replies must be JSON text within the interpretation limit and satisfy the strict contract and depth limit. A failed function or unreadable reply falls back to interpretation. Every result with a supplied reader carries `reader`: `read` with a field's `failures`, or `failed` with a bounded failure preview and no field findings. An early refusal that prevented a call records that the reader was not invoked. No reader means no record.

A numeric proposal must appear exactly in the number read; two fields sharing a value need two occurrences. If every supporting occurrence is flagged suspect or changed, the field asks. Different numeric values from the two readers also ask. A reader's null preserves an interpreted value; otherwise a required null asks, while an optional null takes its declared default only when the typed check permits it. That check removes proposal-claimed values and the reader's foreign, reference, unit, yearish, phone, weak, and loose occurrences, then asks about an unreadable number, a number without a value, or a value within the shape's inclusive bounds. It uses no word rule or inferred field kind. Nonnumeric proposals have no exact check and ask.

Accepted proposals carry `{ category: 'proposed', detail: 'reader' }` in `basis`. Exact occurrence checks do not prove that a number describes the proposed field. Show the values beside questions so a person can correct them. A validated answer resolves its field. Answering reads the original message through the host reader again and ignores held reader evidence and proposed values. The reply can differ and introduce new questions; a host wanting one reply per message can cache in its own reader function.

The `support` check retains preceding-word and following-word doubts from interpretation. When interpretation supplies no value for a field, a refusal naming that field with reason `preceding-word`, `following-word`, `unreadable`, `negation`, `correction`, or `collection` also fails support, even when the reader proposes a different stated number. The field asks. Refusals for `anchor-tie`, `unanchored`, or another reason add no field-level restriction; the existing checks still apply. A field with an interpreted value keeps its existing checks.

Unanchored occurrences can support a proposal. Enough occurrences without neighboring-word doubts must remain for all fields claiming the value; a clean years occurrence cannot also support a refused amount. When refusal records are omitted at the cap, a numeric proposal for a field with no interpreted value fails `support`, even if its occurrence has a recorded unanchored refusal: an omitted refusal may name that field. Interpreted fields keep their existing occurrence checks, under which unrecorded occurrences cannot establish support and recorded unanchored occurrences can still support their values. A validated answer resolves its field despite omitted refusals. The typed check also reads nullable numbers and each numeric arm of a union, using that arm's bounds.

## Read candidates from kept records

The `inferDecisionModelVocabulary` function reads the records a host keeps and counts the evidence for and against candidate words and field aliases, for each recipe the records name. The function proposes, and a person adopts. Nothing here changes a recipe.

Each record holds a `message`, the optional `recipe` a person confirmed, and optional `fields` with what's known for that message. A record with no `recipe`, or with the recipe `none`, counts against every recipe and gets no entry of its own. An invalid list or record throws `DecisionModelError`, naming the record where it can, and `decisionModelRecordContract` bounds a `message` at `INTERPRET_TEXT_LIMIT`.

The following records produce a booking recipe's counts:

```ts
import { inferDecisionModelVocabulary } from '@orkestrel/learn'

const [booking] = inferDecisionModelVocabulary([
	{ message: 'a table for 5', recipe: 'booking', fields: { party: 5 } },
	{ message: 'a table for 2', recipe: 'booking', fields: { party: 2 } },
	{ message: 'cancel my table for 4', recipe: 'booking', fields: { party: 4 } },
	{ message: 'room for 3 person', recipe: 'hotel', fields: { guests: 3 } },
	{ message: 'what time do you open' },
])
booking?.own // 3
booking?.others // 2
booking?.words.find((word) => word.text === 'table') // { text: 'table', support: 3, contradiction: 0 }
booking?.words.find((word) => word.text === 'cancel') // { text: 'cancel', support: 1, contradiction: 0 }
booking?.aliases.party?.[0] // { text: 'for', support: 3, contradiction: 0, elsewhere: 1 }
booking?.aliases.party?.[1] // { text: 'table for', support: 3, contradiction: 0, elsewhere: 0 }
```

`own` and `others` count the records that are and aren't this recipe's. On a word, `support` counts this recipe's records naming it, and `contradiction` counts the records naming it that aren't this recipe's. Candidates are ordered by `support` descending, then by text, and recipes and fields by name. The result is a plain JSON value with counts and no rates, because a rate derives from the counts.

### Why a person adopts

A word that must refuse a recipe looks exactly like a word that names it: `cancel` on a booking recipe has high support and almost no contradiction. Automatic adoption took it. On one held-out read across two corpora, automatically adopted words gained a recipe on 66 and 21 off-topic turns, where adopted aliases and a person-chosen word gained none. A person reads what the decided rows say. Declare a request a recipe mustn't decide as its own recipe; see [Results and answers](#results-and-answers) for the cancellation recipe.

Real labels show the same thing, and a word can't fix it. On a corpus with a true intent on each dialog, about a quarter of first messages naming `refund` asked for one, 48 of 189 on one split and 43 of 187 on the other, and most of the rest asked about an existing refund. Contradiction refuses `refund`, so a threshold has nothing better to adopt: it took `mind`, then `changed` and `mind`, on two parts of one split, and nothing on two parts of the other. Those two words named a true request on 50 percent of the turns naming them on rows they didn't come from, and reached 27 percent of requests. So a rule's adoption isn't stable, and this request belongs to the recipe question or its own recipe. Declaring status as its own recipe moved 41 and 54 of those messages to the recipe question, and lost no request.

### Read the alias counts

A candidate is the plain word, or the plain two words, directly before or directly after a stated number. The following counts describe one candidate on one field:

- `support` counts occurrences on this recipe's records where the number equals the field's known value.
- `contradiction` counts occurrences on this recipe's records whose message states the field's known value, where the number differs from it.
- `elsewhere` counts occurrences beside a number on records that aren't this recipe's.

Read `elsewhere` apart from `contradiction`, and never add them. An alias applies only after its recipe is chosen, so a number beside `person` on a train request says nothing against `person` as an alias on a hotel recipe. A count of `elsewhere` isn't evidence against an alias.

A record of this recipe with no known number on the field, or whose message doesn't state that number, is neutral for that field's aliases, because a person's answer isn't automatically a label. The field's own name isn't a candidate, and a candidate appears only with `support` above 0.

Words and numbers read as interpretation reads them, through `createNormalizer`, `tokenize`, and `scanNumbers`, taking readable numbers only, so `nights.` doesn't count as `nights`. `DECISION_MODEL_WORD_PATTERN` admits letters, with an apostrophe or hyphen only inside them. The function holds no vocabulary or stop list, so its output is long and a person reads it.

A two-word alias binds "a table for 5" and doesn't bind "a table for 5 at 6", because interpretation refuses a number followed by another word. The reading is by token, so `for` counts as beside the number in "a table for, 5", where interpretation doesn't bind an alias across the comma. The counts apply none of interpretation's binding or refusal rules, so a candidate can count where interpretation wouldn't bind it.

Counts alone can't choose an alias either. On one development read, `for` and `at` passed the same thresholds as `table for`, and read "Friday at 8" and "thanks a million for your help" as parties of 8 and 1,000,000. `table for` also reads a number before it, so "book one table for monday" holds 1. Read the decided rows before you adopt.

## Check occurrence support

```ts
import { scanNumbers } from '@orkestrel/interpret'
import { matchesDecisionModelSupport } from '@orkestrel/learn'

matchesDecisionModelSupport(25, { amount: 25 }, scanNumbers('amount 25')) // true
```

## Recognize a signal

```ts
import { isDecisionModelSignal } from '@orkestrel/learn'

isDecisionModelSignal(new AbortController().signal) // true
```

## Reader request

```ts
import type { DecisionModelReaderRequest } from '@orkestrel/learn'

const request: DecisionModelReaderRequest = {
	system: 'Copy stated values.',
	user: 'amount 50',
	schema: {},
}
```

## Host reader

```ts
import type { DecisionModelReaderFunction } from '@orkestrel/learn'

const reader: DecisionModelReaderFunction = async () => '{"amount":25}'
```

## Cancel a call

```ts
import type { DecisionModelCallOptions } from '@orkestrel/learn'

const controller = new AbortController()
const options: DecisionModelCallOptions = { signal: controller.signal }
```

## Read a text refusal

```ts
import type { DecisionModelFault } from '@orkestrel/learn'

const fault: DecisionModelFault = { code: 'TEXT_LIMIT' }
```

## Name a failed check

```ts
import type { DecisionModelReaderCheck } from '@orkestrel/learn'

const check: DecisionModelReaderCheck = 'appears'
```

## Read field evidence

```ts
import type { DecisionModelReaderField } from '@orkestrel/learn'

const field: DecisionModelReaderField = { field: 'amount', failures: ['appears'] }
```

## Read a failure

```ts
import type { DecisionModelReaderResult } from '@orkestrel/learn'

const reader: DecisionModelReaderResult = { status: 'failed', reason: 'Unavailable', fields: [] }
```

## Read an admitted proposal

```ts
import type { DecisionModelProposalResult } from '@orkestrel/learn'

const proposal: DecisionModelProposalResult = { status: 'read', value: { amount: 25 } }
```

## Read the fill instruction

```ts
import { DECISION_MODEL_READER_PROMPT } from '@orkestrel/learn'

DECISION_MODEL_READER_PROMPT.startsWith('You fill') // true
```

## Read the choice instruction

```ts
import { DECISION_MODEL_CHOICE_PROMPT } from '@orkestrel/learn'

DECISION_MODEL_CHOICE_PROMPT.startsWith('You choose') // true
```

## Name an exact check

```ts
import { DECISION_MODEL_READER_CHECKS } from '@orkestrel/learn'

DECISION_MODEL_READER_CHECKS.includes('appears') // true
```

## Check a proposal

```ts
import { numberShape, objectShape } from '@orkestrel/contract'
import { scanNumbers } from '@orkestrel/interpret'
import { scanDecisionModelProposal } from '@orkestrel/learn'

const shape = objectShape({ amount: numberShape() })
const fields = scanDecisionModelProposal(shape, { amount: 25 }, scanNumbers('amount 25'), [], {})
fields[0]?.failures // []
```

## Preserve an interpreted value

```ts
import { matchesDecisionModelAgreement } from '@orkestrel/learn'

matchesDecisionModelAgreement(null, {
	name: 'amount',
	value: 25,
	confidence: 1,
	provenance: { category: 'extracted' },
}) // true
```

## Check a stated value

```ts
import { scanNumbers } from '@orkestrel/interpret'
import { matchesDecisionModelNumber } from '@orkestrel/learn'

matchesDecisionModelNumber(25, scanNumbers('amount 25')) // true
```

## Check shared values

```ts
import { scanNumbers } from '@orkestrel/interpret'
import { matchesDecisionModelMultiplicity } from '@orkestrel/learn'

matchesDecisionModelMultiplicity(25, { amount: 25, income: 25 }, scanNumbers('amount 25')) // false
```

## Check an empty optional

```ts
import { numberShape } from '@orkestrel/contract'
import { scanNumbers } from '@orkestrel/interpret'
import { hasDecisionModelRemainder } from '@orkestrel/learn'

hasDecisionModelRemainder(numberShape({ min: 10 }), {}, scanNumbers('amount 25')) // true
```

## Check a current value

```ts
import { scanNumbers } from '@orkestrel/interpret'
import { matchesDecisionModelRevision } from '@orkestrel/learn'

matchesDecisionModelRevision(25, scanNumbers('amount 25')) // true
```

## Compile a proposal shape

```ts
import { createContract, numberShape, objectShape } from '@orkestrel/contract'
import { compileDecisionModelProposal } from '@orkestrel/learn'

const shape = objectShape({ amount: numberShape() })
createContract(compileDecisionModelProposal(shape)).is({ amount: null }) // true
```

## Validate reader evidence

```ts
import { createContract } from '@orkestrel/contract'
import { decisionModelReaderShape } from '@orkestrel/learn'

createContract(decisionModelReaderShape).is({ status: 'read', fields: [] }) // true
```

## Surface

The following table is checked against the core declarations and their doc blocks:

| Name                               | Kind      | Signature                                                                                                                                                                                                                                                                                                                                                                  | Summary                                                                                                        |
| ---------------------------------- | --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `DECISION_MODEL_STATUSES`          | const     | `readonly ["decided", "asked", "undecided"]`                                                                                                                                                                                                                                                                                                                               | Lists the outcomes a decision model can return.                                                                |
| `DecisionModelStatus`              | type      | `(typeof DECISION_MODEL_STATUSES)[number]`                                                                                                                                                                                                                                                                                                                                 | Names the decision, clarification, or refusal outcome.                                                         |
| `buildDecisionModelReasons`        | function  | `(result: ProgramResult, faults?: readonly AuditFault[]) => readonly string[]`                                                                                                                                                                                                                                                                                             | Describes the findings and authority limits that explain a program outcome.                                    |
| `DecisionModel`                    | class     | `new (options: DecisionModelOptions) => DecisionModelInterface`                                                                                                                                                                                                                                                                                                            | Composes interpretation, optional host proposals, and declared decision rules.                                 |
| `DecisionModelEventMap`            | type      | `{ readonly decide: readonly [result: DecisionModelResult]; readonly answer: readonly [result: DecisionModelResult]; }`                                                                                                                                                                                                                                                    | Names the completed model operations observers can receive.                                                    |
| `DecisionModelInterface`           | interface | `{ emitter, decide(), answer(), destroy() }`                                                                                                                                                                                                                                                                                                                               | Defines message decisions and validated continuations with optional host proposals.                            |
| `DECISION_MODEL_ERROR_BRAND`       | const     | `unique symbol`                                                                                                                                                                                                                                                                                                                                                            | Identifies model errors across installed copies and module formats.                                            |
| `DecisionModelError`               | class     | `new (message: string) => DecisionModelError`                                                                                                                                                                                                                                                                                                                              | Reports an invalid decision recipe before a model accepts messages, or invalid records before they're counted. |
| `DecisionModelOptions`             | interface | `{ recipes, reader?, on?, error? }`                                                                                                                                                                                                                                                                                                                                        | Configures the decisions available to one model.                                                               |
| `DecisionModelRecipe`              | interface | `{ id, name, words, aliases?, shape, qualification, rating, authority }`                                                                                                                                                                                                                                                                                                   | Declares a decision's vocabulary, subject, rules, rating, and authority.                                       |
| `DecisionModelResult`              | interface | `{ status, message, recipe?, answers, basis, refusals?, normalized?, fault?, reader?, questions, reasons, decision?, result? }`                                                                                                                                                                                                                                            | Carries a decision, questions, or reasons no decision could be made.                                           |
| `DecisionModelSelection`           | interface | `{ recipe }`                                                                                                                                                                                                                                                                                                                                                               | Selects a recipe explicitly, with `none` declining every recipe.                                               |
| `buildDecisionModelQuestions`      | function  | `(recipe: Recipe, faults: readonly AuditFault[]) => readonly Ambiguity[]`                                                                                                                                                                                                                                                                                                  | Converts reached subject faults into questions using the recipe's field descriptions.                          |
| `compileDecisionModelRecipe`       | function  | `(recipe: DecisionModelRecipe) => Recipe`                                                                                                                                                                                                                                                                                                                                  | Derives interpretation fields from the decision's shape and explicit vocabulary.                               |
| `createDecisionModel`              | function  | `(options: DecisionModelOptions) => DecisionModelInterface`                                                                                                                                                                                                                                                                                                                | Creates a model from explicitly authored decision recipes.                                                     |
| `isDecisionModelError`             | function  | `(value: unknown) => value is DecisionModelError`                                                                                                                                                                                                                                                                                                                          | Checks whether an error carries the model definition error contract across copies.                             |
| `decisionModelResultContract`      | const     | `ContractInterface<unknown>`                                                                                                                                                                                                                                                                                                                                               | Validates a model result after JSON transport without trusting its evidence as input.                          |
| `decisionModelResultShape`         | const     | `ContractShape`                                                                                                                                                                                                                                                                                                                                                            | Describes the JSON decision result, including its replay inputs and evidence.                                  |
| `DecisionModelRecipeInput`         | interface | `{ id, name, words, aliases?, shape, rules, total, limit }`                                                                                                                                                                                                                                                                                                                | Declares a decision with one rated field and an explicit authority limit.                                      |
| `DecisionModelRule`                | interface | `{ id, premises, effect, message }`                                                                                                                                                                                                                                                                                                                                        | Declares a restriction or referral with its premises and authored message.                                     |
| `DECISION_MODEL_CONCLUSION_PREFIX` | const     | `"@learn:rule:"`                                                                                                                                                                                                                                                                                                                                                           | Names the reserved prefix for compiled rule conclusions.                                                       |
| `createRecipe`                     | function  | `(input: DecisionModelRecipeInput) => DecisionModelRecipe`                                                                                                                                                                                                                                                                                                                 | Creates a validated decision recipe from rules, one rated field, and an explicit limit.                        |
| `createRestriction`                | function  | `(id: string, premises: readonly Expression[], message: string) => DecisionModelRule`                                                                                                                                                                                                                                                                                      | Creates a restriction from its premises and authored message.                                                  |
| `createReferral`                   | function  | `(id: string, premises: readonly Expression[], message: string) => DecisionModelRule`                                                                                                                                                                                                                                                                                      | Creates a referral from its premises and authored message.                                                     |
| `compileRecipeDefinition`          | function  | `(input: DecisionModelRecipeInput) => DecisionModelRecipe`                                                                                                                                                                                                                                                                                                                 | Compiles an authoring declaration into qualification, rating, and authority definitions.                       |
| `DecisionModelReaderRequest`       | interface | `{ system, user, schema, signal? }`                                                                                                                                                                                                                                                                                                                                        | Supplies a shape-derived request to a host's proposal reader.                                                  |
| `DecisionModelReaderFunction`      | type      | `(request: DecisionModelReaderRequest) => Promise<string>`                                                                                                                                                                                                                                                                                                                 | Lets a host propose JSON text without deciding the request.                                                    |
| `DecisionModelCallOptions`         | interface | `{ signal? }`                                                                                                                                                                                                                                                                                                                                                              | Supplies caller-owned cancellation for one model operation.                                                    |
| `DecisionModelFault`               | interface | `{ code }`                                                                                                                                                                                                                                                                                                                                                                 | Carries a coded refusal beside the model's reasons.                                                            |
| `DecisionModelReaderCheck`         | type      | `(typeof DECISION_MODEL_READER_CHECKS)[number]`                                                                                                                                                                                                                                                                                                                            | Names the exact checks that can refuse a reader's field proposal.                                              |
| `DecisionModelReaderField`         | interface | `{ field, failures }`                                                                                                                                                                                                                                                                                                                                                      | Records a declared field's failed checks, with an empty list when none failed.                                 |
| `DecisionModelReaderResult`        | type      | `{ readonly status: 'read'; readonly fields: readonly DecisionModelReaderField[]; } \| { readonly status: 'failed'; readonly reason: string; readonly fields: readonly DecisionModelReaderField[]; }`                                                                                                                                                                      | Records a reader's checked fields or a preview of its failure on every outcome.                                |
| `DecisionModelProposalResult`      | type      | `{ readonly status: 'read'; readonly value: JSONRecord; } \| { readonly status: 'failed'; readonly reason: string; }`                                                                                                                                                                                                                                                      | Holds an owned proposal after the host reply crosses its contract.                                             |
| `DECISION_MODEL_READER_PROMPT`     | const     | `"You fill a JSON object from one message. For each field, copy the number the message states for that field, or give null when the message does not state one. If the message changes a value, give the current value. Do not scale, convert, calculate, or estimate a number, and do not use one number for two fields."`                                                | Copies the design's example-free field proposal instruction.                                                   |
| `DECISION_MODEL_CHOICE_PROMPT`     | const     | `"You choose which request a message is about, from a closed list. Give the id of the one request the message asks for. Give none when the message asks for none of them, or when you cannot tell."`                                                                                                                                                                       | Selects only a named request, as a proposal requiring recipe agreement.                                        |
| `DECISION_MODEL_READER_CHECKS`     | const     | `readonly ["appears", "support", "unshared", "typed", "superseded", "disagreement", "nonnumeric", "missing"]`                                                                                                                                                                                                                                                              | Lists the exact checks that can refuse a proposed field.                                                       |
| `scanDecisionModelProposal`        | function  | `(shape: ObjectShape, proposal: JSONRecord, numbers: readonly ReadNumber[], assigned: readonly Entity[], answers: JSONRecord, refusals?: NumberRefusals) => readonly DecisionModelReaderField[]`                                                                                                                                                                           | Checks each proposed field against exact occurrences and the independent interpretation.                       |
| `matchesDecisionModelAgreement`    | function  | `(value: JSONValue, entity: Entity \| undefined) => boolean`                                                                                                                                                                                                                                                                                                               | Requires both readers to agree when both supply a value.                                                       |
| `matchesDecisionModelNumber`       | function  | `(value: number, numbers: readonly ReadNumber[]) => boolean`                                                                                                                                                                                                                                                                                                               | Requires a proposal to equal an exact number read from the message.                                            |
| `matchesDecisionModelMultiplicity` | function  | `(value: number, proposal: JSONRecord, numbers: readonly ReadNumber[]) => boolean`                                                                                                                                                                                                                                                                                         | Requires a distinct stated occurrence for each field sharing a proposed value.                                 |
| `hasDecisionModelRemainder`        | function  | `(shape: ContractShape, proposal: JSONRecord, numbers: readonly ReadNumber[]) => boolean`                                                                                                                                                                                                                                                                                  | Finds an unclaimed numeric occurrence that keeps an optional field uncertain.                                  |
| `matchesDecisionModelRevision`     | function  | `(value: number, numbers: readonly ReadNumber[]) => boolean`                                                                                                                                                                                                                                                                                                               | Requires at least one exact supporting occurrence without a superseded flag.                                   |
| `compileDecisionModelProposal`     | function  | `(shape: ObjectShape) => ObjectShape`                                                                                                                                                                                                                                                                                                                                      | Makes every recipe field required and nullable in the reader's proposal.                                       |
| `decisionModelReaderShape`         | const     | `ContractShape`                                                                                                                                                                                                                                                                                                                                                            | Describes the reader's bounded per-field findings or failure preview.                                          |
| `matchesDecisionModelSupport`      | function  | `(value: number, proposal: JSONRecord, numbers: readonly ReadNumber[], refusals?: NumberRefusals) => boolean`                                                                                                                                                                                                                                                              | Requires enough exact occurrences without a named neighboring-word doubt for all claims.                       |
| `isDecisionModelSignal`            | function  | `(value: unknown) => value is AbortSignal`                                                                                                                                                                                                                                                                                                                                 | Recognizes native abort signals through their platform brand.                                                  |
| `inferDecisionModelVocabulary`     | function  | `(records: readonly DecisionModelRecord[]) => readonly DecisionModelVocabulary[]`                                                                                                                                                                                                                                                                                          | Counts the evidence kept records hold for and against each recipe's candidate words and field aliases.         |
| `DecisionModelRecord`              | interface | `{ message, recipe?, fields? }`                                                                                                                                                                                                                                                                                                                                            | Carries a message a host keeps, with the recipe a person confirmed and the field values known for it.          |
| `DecisionModelVocabulary`          | interface | `{ recipe, own, others, words, aliases }`                                                                                                                                                                                                                                                                                                                                  | Lists one recipe's candidate words and field aliases with the counts of evidence for and against each.         |
| `DecisionModelVocabularyWord`      | interface | `{ text, support, contradiction }`                                                                                                                                                                                                                                                                                                                                         | Counts the records naming a word for a recipe and the records naming it that aren't the recipe's.              |
| `DecisionModelVocabularyAlias`     | interface | `{ elsewhere }`                                                                                                                                                                                                                                                                                                                                                            | Counts a candidate's occurrences beside a number, apart from the same occurrences on other recipes' records.   |
| `DecisionModelNeighbor`            | interface | `{ text, value }`                                                                                                                                                                                                                                                                                                                                                          | Pairs a plain word or two beside a stated number with the value the number reads as.                           |
| `DECISION_MODEL_WORD_PATTERN`      | const     | `RegExp`                                                                                                                                                                                                                                                                                                                                                                   | Matches a token that is a plain word: letters, with an apostrophe or hyphen only inside it.                    |
| `scanDecisionModelNeighbors`       | function  | `(text: string) => readonly DecisionModelNeighbor[]`                                                                                                                                                                                                                                                                                                                       | Reads the plain word and the plain two words directly on each side of every readable number.                   |
| `compareDecisionModelSupport`      | function  | `(left: DecisionModelVocabularyWord, right: DecisionModelVocabularyWord) => number`                                                                                                                                                                                                                                                                                        | Orders candidates by support descending, then by text in code units.                                           |
| `decisionModelRecordShape`         | const     | `import("@orkestrel/contract").ObjectShape<{ message: import("@orkestrel/contract").StringShape; recipe: import("@orkestrel/contract").OptionalShape<import("@orkestrel/contract").StringShape>; fields: import("@orkestrel/contract").OptionalShape<import("@orkestrel/contract").ObjectShape<Record<never, never>, import("@orkestrel/contract").JSONShape>>; }, false>` | Describes a kept message bounded at the interpretation limit, with its confirmed recipe and known values.      |
| `decisionModelRecordContract`      | const     | `ContractInterface<DecisionModelRecord>`                                                                                                                                                                                                                                                                                                                                   | Validates one kept record before its counts are read.                                                          |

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
- [Vocabulary tests](../tests/src/core/inferers.test.ts) execute the candidates example and the alias binding it states, and exercise each count and refusal.

## See also

See the [guide index](README.md) for the directory map and continuation plan. See [AGENTS.md](../AGENTS.md) for the convention authority.
