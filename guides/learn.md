# Learner

> Environment-agnostic TypeScript decisions from declared shapes and rules.

A decision model reads a message against an explicitly authored recipe. It returns a decision and its basis, questions about missing or invalid inputs, or reasons it could not decide. The public import is `@orkestrel/learn`. The package remains unpublished.

The recipe declares its vocabulary, input shape, eligibility rules, rulings, rating, and authority. The model derives field anchors and the family's execution definitions; it supplies no domain rules. It runs without a language-model reader and makes no claim of training or calibrated probabilities.

The retained regression API and cost experiment are documented below. They do not train the decision model.

## Decide an equipment loan

This example requires two years in business, refers low income for review, and requires collateral when a large loan reaches the security rule. The rating records the requested amount. The authority may approve, deny, or submit it; an amount above its limit yields no decision.

```ts
import type { DecisionModelRecipe } from '@orkestrel/learn'
import { createDecisionModel } from '@orkestrel/learn'
import { numberShape, objectShape, optionalShape } from '@orkestrel/contract'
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

export function createLoanRecipe(): DecisionModelRecipe {
	const shape = objectShape({
		amount: numberShape({ min: 1 }),
		income: numberShape({ min: 0 }),
		years: numberShape({ min: 0, description: 'How many years has the business operated?' }),
		collateral: optionalShape(numberShape({ min: 0 })),
	})
	const gates = createLogicalDefinition('gates', 'Eligibility', [
		createRule('young', [createAtom('years', 'below', 2)], createAtom('blocked', 'equals', true)),
		createRule(
			'review',
			[createAtom('income', 'below', 10000)],
			createAtom('reviewed', 'equals', true),
		),
		createRule(
			'thin',
			[createAtom('amount', 'above', 100000), createAtom('collateral', 'below', 10000)],
			createAtom('unsecured', 'equals', true),
		),
	])
	const qualification = createQualificationDefinition('eligibility', 'Loan eligibility', [gates], {
		rulings: [
			createRuling('history', 'gates', 'young', 'restriction', {
				message: 'Two years in business are required.',
			}),
			createRuling('review', 'gates', 'review', 'referral', {
				message: 'Low income needs review.',
			}),
			createRuling('security', 'gates', 'thin', 'restriction', {
				message: 'A large loan needs collateral.',
			}),
		],
	})
	const rating = buildRatingDefinition('rating', 'Loan amount', [
		buildLineDefinition(
			'amount',
			'Amount',
			createQuantitativeDefinition('amount', 'Amount', [
				createFactorGroup('amount', 'sum', [createFieldFactor('amount', 'amount')]),
			]),
		),
	])
	const authority = createLogicalDefinition('authority', 'Loan authority', [
		createRule(
			'cap',
			[
				createAtom(['outcome', 'rated'], 'equals', true),
				createAtom(['outcome', 'total'], 'above', 2000000),
			],
			createAtom('capped', 'equals', true),
		),
	])
	return {
		id: 'loan',
		name: 'Equipment loan',
		words: ['loan'],
		shape,
		qualification,
		rating,
		authority,
	}
}

const model = createDecisionModel({ recipes: [createLoanRecipe()] })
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

| Name                         | Kind      | Signature                                                                            | Summary                                                                              |
| ---------------------------- | --------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ |
| `REGRESSION_DEFAULTS`        | const     | `Readonly<{ hidden: 8; epochs: 2000; rate: 0.1; seed: 20261102; decay: 0.0001; }>`   | Supplies fitting defaults used when an option is absent.                             |
| `REGRESSION_ERROR_BRAND`     | const     | `unique symbol`                                                                      | Identifies errors across installed copies and module formats.                        |
| `REGRESSION_ERROR_CODES`     | const     | `readonly ["INPUT", "ARTIFACT", "OPTIONS", "NUMERIC"]`                               | Lists the machine-readable reasons a numerical boundary can refuse work.             |
| `REGRESSION_LIMITS`          | const     | `Readonly<{ features: 64; hidden: 64; epochs: 10000; samples: 10000; }>`             | Bounds the predictor shape and the work admitted by one fit.                         |
| `Regression`                 | interface | `{ version, features, target, hidden, output }`                                      | Represents a versioned scalar predictor with optional tanh hidden units.             |
| `RegressionError`            | class     | `new (message: string, code: RegressionErrorCode) => RegressionError`                | Reports a refused numerical boundary with a stable code.                             |
| `RegressionErrorCode`        | type      | `(typeof REGRESSION_ERROR_CODES)[number]`                                            | Names a refused input, artifact, setting, or numerical result.                       |
| `RegressionEvaluation`       | interface | `{ input, hidden, output }`                                                          | Represents normalized features, hidden activations, and a normalized output.         |
| `RegressionGradient`         | interface | `{ hidden, output }`                                                                 | Represents derivatives for every fitted weight and intercept.                        |
| `RegressionOptions`          | interface | `{ hidden?, epochs?, rate?, seed?, decay?, yield? }`                                 | Configures deterministic batch fitting and its cooperative scheduling boundary.      |
| `RegressionSample`           | interface | `{ input, output }`                                                                  | Represents a finite feature vector and its scalar target.                            |
| `RegressionScale`            | interface | `{ mean, deviation }`                                                                | Represents the location and positive scale fitted from training observations.        |
| `RegressionSettings`         | interface | `{ hidden, epochs, rate, seed, decay, yield }`                                       | Represents validated fitting settings with defaults resolved.                        |
| `RegressionStep`             | interface | `{ epoch, loss, artifact }`                                                          | Represents an epoch's normalized mean half-squared loss and owned artifact.          |
| `RegressionTrainer`          | class     | `new (options?: RegressionOptions) => RegressionTrainerInterface`                    | Fits isolated deterministic predictors and streams immutable epoch snapshots.        |
| `RegressionTrainerInterface` | interface | `{ fit() }`                                                                          | Declares a stream of completed fitting epochs with optional cancellation.            |
| `RegressionUnit`             | interface | `{ weights, bias }`                                                                  | Represents an affine unit's ordered coefficients and intercept.                      |
| `RegressionYieldFunction`    | type      | `() => Promise<void>`                                                                | Declares the yield awaited between fitting epochs.                                   |
| `Regressor`                  | class     | `new (artifact: unknown) => RegressorInterface`                                      | Owns a frozen scalar predictor and restores its fitted target scale.                 |
| `RegressorInterface`         | interface | `{ artifact, predict() }`                                                            | Declares immutable prediction and artifact access.                                   |
| `buildRegression`            | function  | `(samples: readonly RegressionSample[], settings: RegressionSettings) => Regression` | Builds normalization and initial coefficients from owned compatible observations.    |
| `cloneRegression`            | function  | `(value: unknown) => Regression`                                                     | Captures an artifact as an independent deeply frozen JSON snapshot.                  |
| `cloneRegressionSamples`     | function  | `(value: unknown) => readonly RegressionSample[]`                                    | Captures compatible observations without retaining caller-owned arrays.              |
| `computeRegressionAffine`    | function  | `(unit: RegressionUnit, input: readonly number[]) => number`                         | Computes an affine unit over a vector with matching dimensions.                      |
| `computeRegressionGradient`  | function  | `(artifact: Regression, samples: readonly RegressionSample[]) => RegressionGradient` | Differentiates normalized mean half-squared error with respect to every coefficient. |
| `computeRegressionLoss`      | function  | `(artifact: Regression, samples: readonly RegressionSample[]) => number`             | Computes normalized mean half-squared error over compatible observations.            |
| `computeRegressionWeight`    | function  | `(seed: number, index: number, input: number, output: number) => number`             | Derives a deterministic initialization coefficient without host randomness.          |
| `evaluateRegression`         | function  | `(artifact: Regression, input: readonly number[]) => RegressionEvaluation`           | Evaluates normalized features and optional tanh units for a validated artifact.      |
| `fitRegressionScale`         | function  | `(values: readonly number[]) => RegressionScale`                                     | Fits a mean and population deviation while preserving constant dimensions.           |
| `isRegression`               | function  | `(value: unknown) => value is Regression`                                            | Checks whether an artifact has a supported version and consistent finite dimensions. |
| `isRegressionError`          | function  | `(value: unknown) => value is RegressionError`                                       | Checks whether an error carries the numerical contract across module copies.         |
| `isRegressionSample`         | function  | `(value: unknown) => value is RegressionSample`                                      | Checks whether a sample contains a bounded dense input and finite target.            |
| `isRegressionScale`          | function  | `(value: unknown) => value is RegressionScale`                                       | Checks whether a scale contains a finite mean and a positive finite deviation.       |
| `isRegressionUnit`           | function  | `(value: unknown) => value is RegressionUnit`                                        | Checks whether an affine unit contains dense finite coefficients.                    |
| `resolveRegressionOptions`   | function  | `(options?: RegressionOptions) => RegressionSettings`                                | Resolves and validates fitting controls without retaining the options record.        |
| `yieldRegressionTurn`        | function  | `() => Promise<void>`                                                                | Yields one event-loop turn, without the minimum delay a host timer adds.             |

| Name                          | Kind      | Signature                                                                                                               | Summary                                                                               |
| ----------------------------- | --------- | ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `DECISION_MODEL_STATUSES`     | const     | `readonly ["decided", "asked", "undecided"]`                                                                            | Lists the outcomes a decision model can return.                                       |
| `DecisionModelStatus`         | type      | `(typeof DECISION_MODEL_STATUSES)[number]`                                                                              | Names the decision, clarification, or refusal outcome.                                |
| `buildDecisionModelReasons`   | function  | `(result: ProgramResult, faults?: readonly AuditFault[]) => readonly string[]`                                          | Describes the findings and authority limits that explain a program outcome.           |
| `DecisionModel`               | class     | `new (options: DecisionModelOptions) => DecisionModelInterface`                                                         | Composes message interpretation and decision rules without a language model.          |
| `DecisionModelEventMap`       | type      | `{ readonly decide: readonly [result: DecisionModelResult]; readonly answer: readonly [result: DecisionModelResult]; }` | Names the completed model operations observers can receive.                           |
| `DecisionModelInterface`      | interface | `{ emitter, decide(), answer(), destroy() }`                                                                            | Defines message decisions and validated continuations without a reader.               |
| `DECISION_MODEL_ERROR_BRAND`  | const     | `unique symbol`                                                                                                         | Identifies model errors across installed copies and module formats.                   |
| `DecisionModelError`          | class     | `new (message: string) => DecisionModelError`                                                                           | Reports an invalid decision recipe before a model accepts messages.                   |
| `DecisionModelOptions`        | interface | `{ recipes, on?, error? }`                                                                                              | Configures the decisions available to one model.                                      |
| `DecisionModelRecipe`         | interface | `{ id, name, words, aliases?, shape, qualification, rating, authority }`                                                | Declares a decision's vocabulary, subject, rules, rating, and authority.              |
| `DecisionModelResult`         | interface | `{ status, message, recipe?, answers, basis, refusals?, questions, reasons, decision?, result? }`                       | Carries a decision, questions, or reasons no decision could be made.                  |
| `DecisionModelSelection`      | interface | `{ recipe }`                                                                                                            | Selects a recipe explicitly, with `none` declining every recipe.                      |
| `buildDecisionModelQuestions` | function  | `(recipe: Recipe, faults: readonly AuditFault[]) => readonly Ambiguity[]`                                               | Converts reached subject faults into questions using the recipe's field descriptions. |
| `compileDecisionModelRecipe`  | function  | `(recipe: DecisionModelRecipe) => Recipe`                                                                               | Derives interpretation fields from the decision's shape and explicit vocabulary.      |
| `createDecisionModel`         | function  | `(options: DecisionModelOptions) => DecisionModelInterface`                                                             | Creates a model from explicitly authored decision recipes.                            |
| `isDecisionModelError`        | function  | `(value: unknown) => value is DecisionModelError`                                                                       | Checks whether an error carries the model definition error contract across copies.    |
| `decisionModelResultContract` | const     | `ContractInterface<unknown>`                                                                                            | Validates a model result after JSON transport without trusting its evidence as input. |
| `decisionModelResultShape`    | const     | `ContractShape`                                                                                                         | Describes the JSON decision result, including its replay inputs and evidence.         |

## Methods

The classes implement these interfaces. Readonly data properties, including the predictor's owned artifact, appear in the surface table.

#### `RegressorInterface`

| Name      | Summary                                                                         |
| --------- | ------------------------------------------------------------------------------- |
| `predict` | Predicts a finite scalar from a dense vector matching the fitted feature width. |

#### `RegressionTrainerInterface`

| Name  | Summary                                                                          |
| ----- | -------------------------------------------------------------------------------- |
| `fit` | Fits isolated parameters and yields initialization followed by completed epochs. |

#### `DecisionModelInterface`

| Name      | Summary                                                                    |
| --------- | -------------------------------------------------------------------------- |
| `decide`  | Resolves a message to a decision, questions, or refusal reasons.           |
| `answer`  | Rebuilds an asked result using validated answers and the original message. |
| `destroy` | Releases program and observer resources.                                   |

## Fitting and prediction

Training standardizes each feature and the scalar target using the training rows. A constant column uses deviation one. Each epoch applies a full-batch gradient step; the reported loss is the mean half-squared error in standardized target units. The decay option adds weight decay to the update. It does not change the displayed data loss.

The trainer yields epoch zero before updates and one snapshot after every completed epoch. Each fit owns its samples and parameters. Earlier artifacts remain unchanged when the fit advances. The same samples, seed, options, and arithmetic produce the same weights; real timing observations vary between runs.

With no options, the trainer fits one 8-unit `tanh` layer for 2000 epochs at rate 0.1. On a logarithmic cost target, these settings beat a fitted threshold on fresh real tasks, measured on one host over four tasks with a real choice to make. Set `hidden` to 0 for a linear model when the decision boundary is a straight line.

Between epochs the trainer awaits `yieldRegressionTurn`, which returns control to the host's event loop without a timer's minimum delay. A zero-delay timer measured 15.4 ms per call on a Windows host, which would add about 30 seconds of idle waiting to a default fit. Supply your own yield to pace a fit differently; a replacement must return control to the host, because a resolved promise alone does not let a browser paint or an abort arrive. Cancellation is checked before the fit and between epochs; a single synchronous epoch is not interrupted. Keep dataset size and width within the declared limits.

Prediction validates feature length and finite values. Importing an artifact through the predictor validates its version and dimensions, copies the data, and freezes the owned model. JSON serialization preserves the artifact's parameters and normalization state. Numeric overflow is refused with a coded error; the core does not silently turn an invalid numerical result into a prediction.

Build one `Regressor` and reuse it. Importing an artifact takes far longer than a prediction: about 200 µs against about 4 µs per prediction for the default width, measured on one host.

The regression API does not learn categorical semantics, tokenize language, discover features, or estimate uncertainty. The cost experiment owns feature meaning, target transforms, split policy, scheduling, and persistence.

## Fit a cost

Fit a positive cost on its natural logarithm with `Math.log`. A change of unit then only shifts the target, which training's normalization removes, so the fitted model's choices do not depend on whether you measure in milliseconds or microseconds. `Math.log1p` does not have this property: it flattens costs much smaller than 1, so the same data can fit differently in another unit. Convert a prediction back with `Math.exp`, or compare predicted logarithms directly when you only need the cheaper option.

## Examples

The following example fits a line in one full-batch step. Its exact inputs make the initial normalized loss 0.5 and the next loss zero. The guide suite executes the example and verifies those values.

### Fit a line

```ts
import { Regressor, RegressionTrainer } from '@orkestrel/learn'

const trainer = new RegressionTrainer({ hidden: 0, epochs: 1, rate: 1, decay: 0 })
const steps = await Array.fromAsync(
	trainer.fit([
		{ input: [-1], output: -1 },
		{ input: [1], output: 1 },
	]),
)
const final = steps.at(-1)
if (final === undefined) throw new Error('Fitting produced no artifact.')
console.log(new Regressor(final.artifact).predict([2])) // 2
```

### Restore an artifact

The exported artifact contains ordinary numbers and arrays. A restored predictor validates the parsed value before use:

```ts
import { Regressor } from '@orkestrel/learn'

const artifact = {
	version: 1,
	features: [{ mean: 0, deviation: 1 }],
	target: { mean: 0, deviation: 1 },
	hidden: [],
	output: { weights: [2], bias: 1 },
}
const parsed: unknown = JSON.parse(JSON.stringify(artifact))
const predictor = new Regressor(parsed)
predictor.predict([3]) // 7
```

## Tests

The following proofs cover the public contract and its numerical implementation:

- [Guide examples and parity](../tests/guides.test.ts) compare exports, signatures, summaries, methods, the README pitch, and the titled fitting example.
- [Trainer tests](../tests/src/core/RegressionTrainer.test.ts) exercise fitting, deterministic isolation, and cancellation.
- [Predictor tests](../tests/src/core/Regressor.test.ts) exercise validated inference and owned artifacts.
- [Numerical helper tests](../tests/src/core/helpers.test.ts) check normalization, the forward pass, and gradients.
- [Validation tests](../tests/src/core/validators.test.ts) exercise admissible shapes and malformed inputs.
- [Artifact cloning tests](../tests/src/core/cloners.test.ts) check ownership and finite sample boundaries.
- [Predictor boundary tests](../tests/src/core/Regressor.test.ts) also exercise coded error recognition.

The per-fit implementation class stays out of the public barrel. Its state is projected into epoch snapshots; the guide test records that single internal declaration explicitly.

## See also

See the [guide index](README.md) for the application and continuation plan. See [AGENTS.md](../AGENTS.md) for the convention authority.
