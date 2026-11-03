# How the current model is built

Moved unchanged from commit `87a6463`. Its status sentences and links describe that commit; `plan.md` § State holds the state.

The package exports scalar regression. The application evaluates a fitted regressor for each legal route, then chooses the smaller estimated elapsed time. This is a decision system composed around a cost model, not a trained probabilistic choice model.

## Computation

For subject count n, factor count f and worker indicator w:

```text
x = [log1p(n), log1p(f), w, w*log1p(n), w*log1p(f)]
y = log1p(elapsed milliseconds)
```

Training fits feature and target means and deviations from training samples only. Constant dimensions use deviation one. Normalized inputs feed either an affine output or a tanh hidden layer followed by an affine output. The output is inverse-scaled, transformed with expm1 and clipped to nonnegative milliseconds.

```text
validated workload
  -> five fixed numerical features
  -> training-fitted normalization
  -> linear 5 -> 1, or dense 5 -> 8 tanh -> 1
  -> inverse target scale and expm1
  -> two elapsed-time estimates
  -> application selects a legal route
```

The linear fit has six trainable numbers: five weights and one bias. The dense fit has 57: 40 hidden weights, eight hidden biases, eight output weights and one output bias. Normalization statistics are additional artifact data, not trainable coefficients.

## Training

The grid uses subject counts 8, 32, 64, 128 and 256 and factor counts 4, 12 and 24. Counts 64 and 256 are held out. Each training workload supplies inline and worker samples. The application uses 160 epochs, rate 0.03, decay 0.0001 and seed 20261102. Hidden width zero selects linear regression; width eight selects the dense model.

The trainer uses full-batch derivatives of mean half-squared error in normalized target units. Weight decay contributes to weight updates, not displayed data loss; biases are not decayed. Yielded epochs own frozen snapshots. Cancellation is checked between cooperative steps, not inside a synchronous arithmetic operation.

The implementation uses ordinary JavaScript number arrays and numbers. It is not a Float32Array tensor engine, quantized model, tokenizer, autodifferentiation framework or transformer runtime. This corrects the report's shorthand about typed-array math: the TypeScript contracts are strict, but the numerical arrays are ordinary arrays.

Code: [types](src/core/types.ts), [trainer](src/core/RegressionTrainer.ts), [fit state](src/core/RegressionFit.ts), [numerical helpers](src/core/helpers.ts), [cost features](app/core/helpers.ts) and [prediction adapter](app/core/inferers.ts).

## New simple controls

The threshold compares fixed inline, fixed worker and both directions of a boundary over n*f. Boundaries use distinct training operation counts. It minimizes mean training elapsed cost. Exact training ties prefer fixed policies before thresholds, and inline before worker. Held-out outcomes are not read while fitting.

The formula fits a line for each route:

```text
estimated milliseconds = max(0, offset + rate * subjects * factors)
```

Coefficients use ordinary least squares in milliseconds, unlike the neural log-duration objective. Constant operation counts produce a mean-cost intercept and zero slope. The differing objective is deliberate: controls should challenge the neural model. A line may extrapolate poorly and is not a calibrated physical law.

## Reports and artifacts

Scalar Regression JSON remains version 1. It contains feature/target normalization and hidden/output parameters. Numerical validation and owned snapshots exist; a complete semantic task identity, dataset hash, host profile and calibration envelope do not.

Completed application reports are version 2. They contain descriptive protocol metadata, feature names, paired raw timings, split labels, fitted controls, both scalar artifacts, per-case choices and regret summaries. The protocol string is not a cryptographic model identity. No new report importer or unknown-JSON classifier is added. Prediction consumes already-owned typed artifacts.

## Decision accounting

For a held-out row, best is the lower observed route median. Total cost is the selected median plus measured selector overhead. Total regret is that cost minus best. Route regret excludes selector overhead. Either route counts as correct on an exact observed tie.

The summary retains total, mean, median, nearest-rank p95 and maximum regret and every selected route. With six held-out rows, nearest-rank p95 equals the maximum. This is descriptive, not a population-tail estimate.

Fixed policies have zero modeled selector overhead. Threshold/formula timing covers in-memory selection. Model timing retains the earlier broader region: construction and validation/copying of the predictor, feature calculation and both route predictions. That asymmetry is disclosed. A future reused-predictor benchmark must name a different region, not silently relabel these totals. Fitting and collection are excluded from per-decision totals and remain part of overall experiment duration.

## What is not learned

The model does not create routes, authorize side effects, understand language, infer arbitrary intents or emit calibrated probabilities. The application supplies legal candidates and exact execution. The core does not import agent, reason, browser APIs or Node APIs. Preserve that ownership when adding a real second consumer.
