# Learner

> Portable TypeScript regression with a measured execution-cost study.

The reusable core fits a scalar number from a fixed-length feature vector. Setting `RegressionOptions.hidden` to zero selects linear regression; a positive width selects one tanh hidden layer and a linear output. The core uses JavaScript arithmetic, with no Python, model download, tensor engine, or host import.

The public import is `@orkestrel/learn`. This workspace is an unpublished working package; use the source alias inside the application or the built package in a local consumer. See the [guide index](README.md) for the browser and Node application.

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

## Fitting and prediction

Training standardizes each feature and the scalar target using the training rows. A constant column uses deviation one. Each epoch applies a full-batch gradient step; the reported loss is the mean half-squared error in standardized target units. The decay option adds weight decay to the update. It does not change the displayed data loss.

The trainer yields epoch zero before updates and one snapshot after every completed epoch. Each fit owns its samples and parameters. Earlier artifacts remain unchanged when the fit advances. The same samples, seed, options, and arithmetic produce the same weights; real timing observations vary between runs.

With no options, the trainer fits one 8-unit `tanh` layer for 2000 epochs at rate 0.1. On a logarithmic cost target, these settings beat a fitted threshold on fresh real tasks, measured on one host over five tasks. Set `hidden` to 0 for a linear model when the decision boundary is a straight line.

Between epochs the trainer awaits `yieldRegressionTurn`, which returns control to the host's event loop without a timer's minimum delay. A zero-delay timer measured 15.4 ms per call on a Windows host, which would add about 30 seconds of idle waiting to a default fit. Supply your own yield to pace a fit differently; a replacement must return control to the host, because a resolved promise alone does not let a browser paint or an abort arrive. Cancellation is checked before the fit and between epochs; a single synchronous epoch is not interrupted. Keep dataset size and width within the declared limits.

Prediction validates feature length and finite values. Importing an artifact through the predictor validates its version and dimensions, copies the data, and freezes the owned model. JSON serialization preserves the artifact's parameters and normalization state. Numeric overflow is refused with a coded error; the core does not silently turn an invalid numerical result into a prediction.

The core does not learn categorical semantics, tokenize language, discover features, or estimate uncertainty. The application owns feature meaning, target transforms, split policy, scheduling, and persistence.

## Fit a cost

Fit a positive cost on its natural logarithm with `Math.log`. A change of unit then only shifts the target, which training's normalization removes, so the fitted model's choices do not depend on whether you measure in milliseconds or microseconds. `Math.log1p` does not have this property: it flattens costs much smaller than 1, so the same data can fit differently in another unit. Convert a prediction back with `Math.exp`, or compare predicted logarithms directly when you only need the cheaper option.

Build one `Regressor` and reuse it. Importing an artifact validates, copies, and freezes it, which takes far longer than a prediction: about 200 µs against about 4 µs per prediction for the default width, measured on one host.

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
