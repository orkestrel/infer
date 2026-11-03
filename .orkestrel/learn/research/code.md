# Absorbcode distillate

Question: what the authored code does, and where it overlaps an installed `@orkestrel` package.

`src/core` is a host-independent scalar regressor. `app/` is one execution-cost experiment that times `@orkestrel/reason` inline and in workers, then fits that regressor. Read from the source at commit `87a6463`. Every `file:line` citation resolves there through `git show 87a6463:<file>`. A bare guide citation such as `worker.md:3-5` resolves in `guides/`. The rule files named as `.claude/rules/` belong to `@orkestrel/scaffold`. Lint-owned syntax is omitted.

## 1. Module map

Reusable means the scalar regressor and its artifact. Cost-specific means the execution-cost experiment.

| Path | Responsibility | Public names | Placement |
| --- | --- | --- | --- |
| `src/core/types.ts` | Artifact, sample, fit options, trainer and predictor contracts. `Regression.hidden` empty selects a linear output (`src/core/types.ts:34-36`). | `RegressionSample`, `RegressionScale`, `RegressionUnit`, `Regression`, `RegressionStep`, `RegressionYieldFunction`, `RegressionOptions`, `RegressionSettings`, `RegressorInterface`, `RegressionTrainerInterface`, `RegressionEvaluation`, `RegressionGradient`, `RegressionErrorCode` | Reusable |
| `src/core/constants.ts` | Defaults, shape limits, error brand and codes (`src/core/constants.ts:6-43`). | `REGRESSION_DEFAULTS`, `REGRESSION_LIMITS`, `REGRESSION_ERROR_BRAND`, `REGRESSION_ERROR_CODES` | Reusable |
| `src/core/errors.ts` | Branded numerical refusal (`src/core/errors.ts:10-42`). | `RegressionError`, `isRegressionError` | Reusable |
| `src/core/validators.ts` | Total guards for scale, unit, sample, and version-1 artifact dimensions (`src/core/validators.ts:11-68`). | `isRegressionScale`, `isRegressionUnit`, `isRegressionSample`, `isRegression` | Reusable |
| `src/core/cloners.ts` | Frozen JSON snapshots of an artifact and of compatible samples (`src/core/cloners.ts:13-62`). | `cloneRegression`, `cloneRegressionSamples` | Reusable |
| `src/core/helpers.ts` | Option bounds, z-score, seeded init, affine map, normalized loss, full-batch gradient (`src/core/helpers.ts:21-300`). | `resolveRegressionOptions`, `fitRegressionScale`, `computeRegressionWeight`, `buildRegression`, `computeRegressionAffine`, `evaluateRegression`, `computeRegressionLoss`, `computeRegressionGradient` | Reusable |
| `src/core/Regressor.ts` | Owns one frozen artifact and denormalizes a prediction (`src/core/Regressor.ts:13-30`). | `Regressor` | Reusable |
| `src/core/RegressionTrainer.ts` | Streams epoch snapshots; each iterator owns its parameters (`src/core/RegressionTrainer.ts:38-61`). | `RegressionTrainer` | Reusable |
| `src/core/RegressionFit.ts` | Mutable full-batch update. Exported from the file, absent from the barrel (`src/core/index.ts:1-8`, `tests/guides.test.ts:5`). | `RegressionFit` | Reusable, interned |
| `src/core/index.ts` | Barrel of the learner (`src/core/index.ts:1-8`). | star re-exports except `RegressionFit` | Reusable |
| `app/core/types.ts` | Cost venues, rows, rules, study result version 2, worker envelopes (`app/core/types.ts:12-193`). | `CostVenue`, `CostModel`, `CostPolicy`, `CostErrorCode`, `CostWork`, `CostCase`, `CostPair`, `CostRow`, `CostTrial`, `CostExecutorInterface`, `CostStudyOptions`, `CostLoss`, `CostPrediction`, `CostRule`, `CostLine`, `CostFormula`, `CostSelection`, `CostMetric`, `CostResult`, `CostTraining`, `CostEvent`, `CostRequest`, `CostReply` | Cost-specific |
| `app/core/constants.ts` | Grid, protocol id, feature names, worker and epoch bounds (`app/core/constants.ts:2-61`). | `COST_VENUES`, `COST_MODELS`, `COST_POLICIES`, `COST_PROTOCOL`, `COST_ERRORS`, `COST_ERROR_BRAND`, `COST_COUNTS`, `COST_HOLDOUT`, `COST_FACTORS`, `COST_REPETITIONS`, `COST_WORKERS`, `COST_EPOCHS`, `COST_FEATURES`, `COST_FIELDS` | Cost-specific |
| `app/core/errors.ts` | Branded application refusal (`app/core/errors.ts:5-28`). | `CostError`, `isCostError` | Cost-specific |
| `app/core/validators.ts` | Work, result, and browser-envelope guards (`app/core/validators.ts:16-45`). | `isCostResults`, `isCostWork`, `isCostRequest`, `isCostReply` | Cost-specific |
| `app/core/helpers.ts` | Grid, workload, parity, medians, threshold, OLS line, replay totals (`app/core/helpers.ts:20-358`). | `buildCostCases`, `buildCostWork`, `partitionCostWork`, `computeCostFeatures`, `computeCostMedian`, `buildCostRow`, `matchesCostResults`, `summarizeCostSelections`, `readCostTraining`, `selectCostRule`, `fitCostRule`, `fitCostLine`, `predictCostFormula`, `buildCostSelection` | Cost-specific |
| `app/core/inferers.ts` | Turns a stored artifact into clipped millisecond estimates and a venue (`app/core/inferers.ts:8-24`). | `predictCosts` | Cost-specific |
| `app/core/CostEngine.ts` | One quantitative reasoner used by every venue (`app/core/CostEngine.ts:8-26`). | `CostEngine` | Cost-specific |
| `app/core/CostStudy.ts` | Measures, fits, and grades one series (`app/core/CostStudy.ts:40-229`). | `CostStudy` | Cost-specific |
| `app/core/index.ts` | Barrel (`app/core/index.ts:1-8`). | star re-exports | Cost-specific |
| `app/browser/types.ts` | Session snapshot, chart geometry, inspection request (`app/browser/types.ts:7-88`). | `CostSessionPhase`, `CostSnapshot`, `CostChangeHandler`, `CostSessionOptions`, `CostPoint`, `CostSeries`, `CostExtent`, `CostFrame`, `CostInspection` | Cost-specific |
| `app/browser/constants.ts` | Page size, plot frame, SVG namespace, policy labels (`app/browser/constants.ts:5-37`). | `COST_PAGE_SIZE`, `COST_PLOT`, `COST_SVG_NAMESPACE`, `COST_POLICY_LABELS` | Cost-specific |
| `app/browser/helpers.ts` | DOM lookup, duration text, chart extent and projection (`app/browser/helpers.ts:9-64`). | `readCostElement`, `formatCostDuration`, `formatCostTick`, `computeCostExtent`, `projectCostPoint` | Cost-specific |
| `app/browser/parsers.ts` | Accepts an inspector pair only on the measured grid (`app/browser/parsers.ts:8-12`). | `parseCostInspection` | Cost-specific |
| `app/browser/factories.ts` | Builds the browser executor when `Worker` exists (`app/browser/factories.ts:6-9`). | `createBrowserExecutor` | Cost-specific |
| `app/browser/executors/CostBrowserExecutor.ts` | Two dedicated workers, one batch, then terminate (`app/browser/executors/CostBrowserExecutor.ts:7-57`). | `CostBrowserExecutor` | Cost-specific |
| `app/browser/executors/CostBrowserJob.ts` | One correlated `postMessage` and its abort (`app/browser/executors/CostBrowserJob.ts:6-83`). | `CostBrowserJob` | Cost-specific |
| `app/browser/executors/CostBrowserWorker.ts` | Worker-side `CostEngine` (`app/browser/executors/CostBrowserWorker.ts:4-32`). | `CostBrowserWorker` | Cost-specific |
| `app/browser/workers/main.ts` | Worker entry calls `start` (`app/browser/workers/main.ts:1-3`). | none | Cost-specific |
| `app/browser/CostChart.ts` | Replaces an SVG group with grid, series, and point titles (`app/browser/CostChart.ts:10-93`). | `CostChart` | Cost-specific |
| `app/browser/CostSession.ts` | One browser `CostStudy`, retained snapshot, observation page (`app/browser/CostSession.ts:11-120`). | `CostSession` | Cost-specific |
| `app/browser/CostApplication.ts` | Binds the shipped page: run, abort, export, inspect, page, charts (`app/browser/CostApplication.ts:17-489`). | `CostApplication` | Cost-specific |
| `app/browser/main.ts` | Loads styles and mounts on `document` (`app/browser/main.ts:1-4`). | none | Cost-specific |
| `app/browser/index.ts` | Barrel (`app/browser/index.ts:1-11`). | star re-exports | Cost-specific |
| `app/browser/index.html` | Study page. Script is `/main.ts` (`app/browser/index.html:353`). | markup ids consumed by `CostApplication` | Cost-specific |
| `app/server/types.ts` | Worker script URL and command options (`app/server/types.ts:2-10`). | `CostNodeExecutorOptions`, `CostCommandOptions` | Cost-specific |
| `app/server/constants.ts` | Usage text (`app/server/constants.ts:2-3`). | `COST_USAGE` | Cost-specific |
| `app/server/parsers.ts` | `[]`, `--help`, or `--output path` (`app/server/parsers.ts:4-13`). | `parseCostCommand` | Cost-specific |
| `app/server/handlers.ts` | Writes stderr and sets `process.exitCode` (`app/server/handlers.ts:2-4`). | `reportCostFailure` | Cost-specific |
| `app/server/CostCommand.ts` | Runs one Node study and optionally writes JSON (`app/server/CostCommand.ts:11-66`). | `CostCommand` | Cost-specific |
| `app/server/CostNodeWorker.ts` | Registers `serveWorker` over `CostEngine` (`app/server/CostNodeWorker.ts:5-13`). | `CostNodeWorker` | Cost-specific |
| `app/server/workers/main.ts` | Worker entry calls `start` (`app/server/workers/main.ts:1-3`). | none | Cost-specific |
| `app/server/executors/CostNodeExecutor.ts` | Partitions into `createNodeWorker` (`app/server/executors/CostNodeExecutor.ts:8-42`). | `CostNodeExecutor` | Cost-specific |
| `app/server/main.ts` | Runs the command (`app/server/main.ts:1-4`). | none | Cost-specific |
| `app/server/index.ts` | Barrel (`app/server/index.ts:1-7`). | star re-exports | Cost-specific |
| `src/styles/index.scss` | Pulls tokens, elements, components, utilities (`src/styles/index.scss:1-4`). | stylesheet | Cost-specific presentation |
| `src/styles/_tokens.scss` | Cascade layers and `--learn-*` tokens (`src/styles/_tokens.scss:1-29`). | tokens | Cost-specific presentation |
| `src/styles/elements/_document.scss` | Document and control resets (`src/styles/elements/_document.scss:1-22`). | element rules | Cost-specific presentation |
| `src/styles/components/_study.scss` | Study-page layout, starting at masthead (`src/styles/components/_study.scss:1-26`). | component rules | Cost-specific presentation |
| `src/styles/utilities/_presentation.scss` | `[hidden]` and `.muted` (`src/styles/utilities/_presentation.scss:1-8`). | utility rules | Cost-specific presentation |
| `src/styles/sheet.ts` | Side-effect import of the sheet (`src/styles/sheet.ts:1`). | none | Cost-specific presentation |
| `src/styles/index.ts` | Re-exports the sheet module (`src/styles/index.ts:1`). | star re-export | Cost-specific presentation |
| `vite.config.ts` | Path aliases from `tsconfig.json`, Playwright browser provider, Vitest projects including `studies` (`vite.config.ts:19-31`, `vite.config.ts:448-526`). | `resolveWorkspacePath`, `peers`, `mergeOverride`, project factories, default config | Workspace harness |
| `package.json` | Package `@orkestrel/learn`. Runtime deps `contract`, `reason`, `worker` (`package.json:86-90`). `npm test` omits `test:studies` (`package.json:51`, `package.json:70`). | manifest | Workspace |
| `tsconfig.json` | Strict no-emit project. `@orkestrel/learn` and `@src/core` both point at `src/core/index.ts` (`tsconfig.json:23-30`). | compiler options | Workspace |

## 2. Model mechanics

Fitting lives in `RegressionTrainer` and `RegressionFit`. The trainer resolves options, clones samples, constructs a fit, yields epoch 0, then awaits the caller’s yield and yields one step per epoch (`src/core/RegressionTrainer.ts:45-60`). `AbortSignal.throwIfAborted` runs before the clone and after each yield (`src/core/RegressionTrainer.ts:49`, `src/core/RegressionTrainer.ts:58`).

`resolveRegressionOptions` fills `REGRESSION_DEFAULTS` and refuses a non-integer hidden count outside `0..64`, epochs outside `1..10000`, rate outside `(0, 1]`, seed outside `0..0xffffffff`, decay outside `[0, 1]`, or a missing yield function (`src/core/helpers.ts:21-69`, `src/core/constants.ts:6-24`). Default hidden count is 8 (`src/core/constants.ts:7`). Hidden count 0 is the linear model (`src/core/types.ts:36`, `src/core/types.ts:77`).

`buildRegression` z-scores each input column and the target with a population deviation, and uses deviation 1 when variance is 0 (`src/core/helpers.ts:78-91`, `src/core/helpers.ts:124-148`). Hidden units and, when hidden count is positive, the output weights come from `computeRegressionWeight` (`src/core/helpers.ts:134-161`). That function is an integer mix of seed and index, scaled by `sqrt(6 / (fanIn + fanOut))`, with no `Math.random` (`src/core/helpers.ts:99-108`). When hidden count is 0, output weights and every bias start at 0 (`src/core/helpers.ts:151-163`).

Each step evaluates every sample, backpropagates mean half-squared error, and applies one full-batch update (`src/core/RegressionFit.ts:26-61`, `src/core/helpers.ts:250-299`). Normalized prediction is an affine map. Hidden activations are `tanh`. With no hidden units the output reads the normalized inputs (`src/core/helpers.ts:173-216`). The hidden gradient multiplies the output weight by `1 - activation²` (`src/core/helpers.ts:262-273`). The recorded loss is the mean of `(normalizedError² / 2)` and excludes weight decay (`src/core/helpers.ts:221-240`). Decay is added only to weight updates, at `rate * decay * weight`; biases receive `rate * derivative` (`src/core/RegressionFit.ts:35-51`). After the update, `isRegression` must still accept the artifact (`src/core/RegressionFit.ts:54-59`).

Prediction multiplies the normalized output by the target deviation and adds the target mean (`src/core/Regressor.ts:24-29`). The stored artifact is version 1: per-feature scales, target scale, hidden units, output unit (`src/core/types.ts:46-51`). `cloneRegression` freezes a JSON clone and refuses a shape `isRegression` rejects (`src/core/cloners.ts:13-29`). Equal samples, seed, rate, decay, hidden count, and epoch count produce equal artifacts in the trainer test (`tests/src/core/RegressionTrainer.test.ts:27-35`). The identity fixture reaches loss 0 and predicts 2 after one exact step (`tests/src/core/RegressionTrainer.test.ts:17-23`). A four-unit tanh net is trained on `2 * tanh(1.4x - 0.3) + 0.5` in that same test (`tests/setup.ts:45-52`, `tests/src/core/RegressionTrainer.test.ts:27-37`).

The shape is one scalar output, one optional tanh layer, full-batch updates, and no optimizer state. A linear model is the empty-hidden setting of that same update. A wider network, another activation, a minibatch, or a classification loss has no path in `src/core`.

The cost experiment calls this machinery twice and also keeps a separate line fit. Training rows are counts 8, 32, and 128; counts 64 and 256 are held out (`app/core/constants.ts:34-37`, `app/core/helpers.ts:19-33`). Each row contributes two samples whose target is `log1p` of the median milliseconds and whose five inputs are `log1p(subjects)`, `log1p(factors)`, a worker indicator, and the two products (`app/core/constants.ts:52-58`, `app/core/CostStudy.ts:80-91`). `linear` uses hidden 0 and `dense` uses hidden 8, both for `COST_EPOCHS` 160, rate 0.03, seed 20261102, decay 0.0001 (`app/core/CostStudy.ts:92-93`, `app/core/CostStudy.ts:160-166`). Those three numbers match `REGRESSION_DEFAULTS` and are written again as literals (`src/core/constants.ts:8-11`). `predictCosts` applies `expm1`, clips each venue at 0, and chooses `inline` when the estimates tie (`app/core/inferers.ts:8-23`).

`fitCostLine` is ordinary least squares of raw milliseconds on `count * factors`, using training rows only, with rate 0 when variance is 0 (`app/core/helpers.ts:300-318`). `predictCostFormula` clips each line at 0 and uses the same tie rule (`app/core/helpers.ts:321-340`). `fitCostRule` picks the fixed venue or threshold on `count * factors` with the lowest training mean (`app/core/helpers.ts:269-297`, `app/core/helpers.ts:251-266`). Held-out grading adds a `performance.now` overhead around the choice and records regret against the faster measured venue (`app/core/CostStudy.ts:190-222`, `app/core/helpers.ts:343-357`). Given the same rows, the trainer path is the seeded full-batch update. The `CostResult` also stores `new Date().toISOString()` and `performance.now` durations (`app/core/CostStudy.ts:109-115`), so the study record follows the host clock.

The studies harness drives the same trainer through `@orkestrel/study` on the analytic curve, with arms `initial` (0 epochs), `baseline` (220), and `trained` (880), hidden 4, seed 12 (`tests/setupStudy.ts:60-87`, `tests/setupStudy.ts:184-192`). That harness does not run the cost grid.

## 3. Orkestrel overlap

A bare guide citation resolves in that package's `guides/` directory.

| Local path and name | Package export | Guide | What differs |
| --- | --- | --- | --- |
| `src/core/validators.ts` `isRegression`, `isRegressionSample`, `isRegressionScale`, `isRegressionUnit`; `src/core/cloners.ts` `cloneRegression` | `@orkestrel/contract` `recordOf`, `arrayOf`, `literalOf`, `holds`, `isFiniteNumber`, `cloneJSONValue` (`src/core/validators.ts:2`, `src/core/cloners.ts:2`) | `contract.md:3-6`, `contract.md:192` | Used. Local guards add version, width, and positive-deviation invariants (`src/core/validators.ts:47-67`). `cloneRegression` translates a failed JSON clone into `RegressionError` (`src/core/cloners.ts:23-28`). |
| `src/core/errors.ts` `RegressionError`, `isRegressionError` | `@orkestrel/contract` `INTRINSICS`, `holds`, `isError` (`src/core/errors.ts:2`, `src/core/errors.ts:17`, `src/core/errors.ts:27-41`) | `contract.md:361-365` | Used. The brand pattern follows the contract error description: registry symbol, identity stamp, subclass and proxy refusal. |
| `app/core/errors.ts` `CostError`, `isCostError` | same brand description; this file imports no contract symbol (`app/core/errors.ts:1-28`) | `contract.md:361-365` | The cost guard uses `instanceof`, `Object.getOwnPropertyDescriptor`, and `try/catch` (`app/core/errors.ts:17-28`). The regression guard uses `holds` and `INTRINSICS` (`src/core/errors.ts:27-41`). Both stamp `Symbol.for` with the error itself (`src/core/constants.ts:31`, `app/core/constants.ts:31`). |
| `app/core/helpers.ts` `matchesCostResults` | no equality export in the contract surface tables searched (`contract.md:230`, `contract.md:241-258`) | `contract.md:212-258` | Local walk uses `Object.is` on leaves and compares own keys of objects and arrays (`app/core/helpers.ts:153-177`). Open whether a package source file outside that guide table exports the same walk. |
| `app/core/CostEngine.ts` `CostEngine`; `app/core/helpers.ts` `buildCostWork` | `@orkestrel/reason` `createReason`, `createQuantitativeReasoner`, `isQuantitativeDefinition`, `isReasonResult` (`app/core/CostEngine.ts:3`, `app/core/validators.ts:13`) | `reason.md:3-6`, `reason.md:10`, `reason.md:1092` | Used as the timed workload. The engine validates, reasons, and destroys (`app/core/CostEngine.ts:15-26`). The definition is a literal (`app/core/helpers.ts:48-75`). The reason guide says a definition is plain data and a `Subject` is any plain record, with no subject guard of its own (`reason.md:1092`). `isCostWork` uses `isRecord` and `isQuantitativeDefinition` (`app/core/validators.ts:21-31`). |
| `app/server/executors/CostNodeExecutor.ts` `CostNodeExecutor`; `app/server/CostNodeWorker.ts` `CostNodeWorker` | `@orkestrel/worker/server` `createNodeWorker`, `serveWorker` (`app/server/executors/CostNodeExecutor.ts:4`, `app/server/CostNodeWorker.ts:1`) | `worker.md:3-5`, `worker.md:17-19`, `worker.md:49-54` | Used. Local code partitions with `partitionCostWork`, checks `isCostWork`, passes `concurrency: COST_WORKERS`, `retries: 0`, `timeout: 30000`, and flattens results (`app/server/executors/CostNodeExecutor.ts:12-33`). `destroy` returns `this.#queue.destroy()` (`app/server/executors/CostNodeExecutor.ts:40-42`). |
| `app/browser/executors/CostBrowserJob.ts` `CostBrowserJob`; `app/browser/executors/CostBrowserExecutor.ts` `CostBrowserExecutor`; `app/core/types.ts` `CostReply` | `@orkestrel/worker/server` `Job`, `isReply`, `Reply` | `worker.md:58-75`, `worker.md:93-94`, `worker.md:107` | The guide’s `Job` takes a `NodeThread`. The browser class takes a dedicated `Worker`, posts `{ id, work }`, and accepts `CostReply` (`app/browser/executors/CostBrowserJob.ts:14-46`, `app/core/types.ts:191-193`). `Reply` is `{ id, ok, value \| error }` (`worker.md:107`). The browser executor keeps two workers and rejects a second batch while `jobs.size > 0` (`app/browser/executors/CostBrowserExecutor.ts:12-28`). The worker guide’s queue accepts FIFO jobs (`queue.md:3-5`). |
| `app/browser/executors/CostBrowserExecutor.ts` fixed `Worker[]` | `@orkestrel/pool` `createPool` — package not in `package.json` | `pool.md:3-4` | The browser list is created up front and terminated together (`app/browser/executors/CostBrowserExecutor.ts:12-20`, `app/browser/executors/CostBrowserExecutor.ts:49-56`). Pool acquire, release, validate, and idle reuse have no local counterpart. The Node path reaches a pool only inside `createNodeWorker` (`worker.md:3-8`). |
| `app/server/executors/CostNodeExecutor.ts` `timeout: 30000`; `app/core/CostStudy.ts` `#yield` | `@orkestrel/timeout` `createTimeout` — package not declared. The worker option is the queue attempt timeout (`worker.md:104`, `queue.md:12-13`) | `timeout.md:3-14` | The 30000 is passed into `createNodeWorker` (`app/server/executors/CostNodeExecutor.ts:18`). `#yield` is `setTimeout(resolve, 0)` between measurements and epochs (`app/core/CostStudy.ts:225-228`). The timeout guide describes a deadline signal, and says the package is one re-armable `setTimeout` (`timeout.md:3-14`). |
| `app/browser/CostSession.ts` `AbortController`; `app/core/CostStudy.ts` `signal`; `app/server/CostCommand.ts` `#interrupt` | `@orkestrel/abort` `createAbort` — package not declared | `abort.md:3-15` | Call sites use a native `AbortController` (`app/browser/CostSession.ts:13`, `app/server/CostCommand.ts:12`, `app/server/CostCommand.ts:64-66`). The abort guide adds a trace id and parent linking on top of that controller (`abort.md:3-6`). No local type adds those fields. |
| `app/core/constants.ts` `COST_EPOCHS`, `COST_COUNTS`, `REGRESSION_LIMITS` in `src/core/constants.ts` | `@orkestrel/budget` `createBudget` — package not declared | `budget.md:3-8` | Local bounds are constants checked before a fit or a workload (`src/core/helpers.ts:39-60`, `app/core/helpers.ts:38-46`). Budget is a running tally whose signal aborts at a ceiling (`budget.md:3-8`). The studies harness does declare study bounds and loads the study package’s budget dependency for fingerprints (`tests/setupStudy.ts:75-80`, `tests/setupStudy.ts:373-374`). |
| `app/browser/CostApplication.ts` `#renderRows`, `#select` | `@orkestrel/table` `createGrid` — package not declared | `table.md:3-10` | The page is `COST_PAGE_SIZE` 9 and a slice of `CostRow` into `tr`/`td` (`app/browser/constants.ts:5`, `app/browser/CostApplication.ts:363-406`). The table guide is a schema, a grid, and a sort/filter/page lens, with drawing left to the host (`table.md:3-10`). |
| `app/browser/CostSession.ts` `change`; `app/core/CostStudy.ts` `CostEvent` | `@orkestrel/emitter` `createEmitter` — declared, no import | `emitter.md:3-7` | The session stores one callback and replaces a snapshot (`app/browser/CostSession.ts:33-36`, `app/browser/CostSession.ts:85-118`). The study yields a tagged `CostEvent` (`app/core/types.ts:168-182`, `app/core/CostStudy.ts:52`). The emitter guide is a fan-out owned by the entity, with isolated listeners (`emitter.md:3-7`). |
| `app/core/CostStudy.ts` `CostStudy` | `@orkestrel/study` `StudySeries`, `StudyDefinition` — imported from tests, not from `app/` | `study.md:3-9` | `CostStudy` measures two venues, fits regressors, and grades regret in the same generator (`app/core/CostStudy.ts:52-128`). Study declares arms, scenarios, and a rubric before execution, meters a request, and seals custody separately from grading (`study.md:7-29`). The regression study uses that engine (`tests/studies/regression.test.ts:1-2`, `tests/setupStudy.ts:427-431`). |
| `app/browser/CostChart.ts` `createElementNS` | `@orkestrel/html` — declared, no import | `html.md:3-4` | The chart builds SVG nodes (`app/browser/CostChart.ts:16-17`). The html guide tokenizes HTML into an AST (`html.md:3-4`). |
| `@orkestrel/browser` | declared `package.json:93` | `browser.md:3-4` | No `from '@orkestrel/browser'` in tracked source. The guide is a Chromium launcher (`browser.md:3-4`). |
| `@orkestrel/capture` | declared `package.json:94`; bin `capture` in `@orkestrel/capture` `package.json` | `capture.md:3` | No TypeScript import. Scripts `journey` and `capture` invoke that bin (`package.json:81-82`). |
| `@orkestrel/guide` | `GuideCommand`, `createGuide` (`tests/guides.test.ts:1`, `tests/guides.test.ts:24`) | used by the guides project | Imported. |
| `@orkestrel/middleware` | declared `package.json:98` | `middleware.md:3-6` | No import. No HTTP middleware in `app/` or `src/`. |
| `@orkestrel/probe` | declared `package.json:99` | `probe.md:3-4` | No import. The Vitest `probe` project collects the runtime probe directory (`vite.config.ts:484-504`). |
| `@orkestrel/router` | declared `package.json:100` | `router.md:3-5` | No import. `app/server` has no route table. |
| `@orkestrel/scaffold` | `tests/setupPolicy.ts:1`, `tests/setupPolicy.ts:20` | vendored policy proof | Imported there. `src/` and `app/` do not import it. |
| `@orkestrel/server` | declared `package.json:102` | `server.md:3-7` | No import. `CostCommand` writes stdout and a file (`app/server/CostCommand.ts:39-55`). The server guide is an HTTP server (`server.md:3-7`). |
| `@orkestrel/test` | `collect`, `waitForDelay`, `waitForCondition`, `createScratch`, journey verbs (`tests/src/core/RegressionTrainer.test.ts:2`, `tests/setup.ts:2`, `tests/app/browser/integration.test.ts:1-15`) | `test.md:3-5` | Imported by tests and setup. Production `src/` and `app/` do not import it. |
| `@microsoft/api-extractor` | `configs/helpers.ts:936`, `tests/setupPolicy.ts:6634` | devDependency `package.json:92` | Has those consumers. |
| `oxfmt`, `oxlint`, `typescript`, `vite`, `vitest`, `@types/node`, `@vitest/browser-playwright`, `playwright`, `sass` | scripts and `vite.config.ts:5`, `configs/browsers.ts:6`, `tsconfig.json:8`, SCSS entries | `package.json:105-113` | Each has a script, config, type, browser, or stylesheet consumer. |

`@orkestrel/queue` is not declared. The Node executor uses it through `createNodeWorker` (`worker.md:3-5`). The browser executor does not enqueue (`app/browser/executors/CostBrowserExecutor.ts:27-28`).

## 4. Wrappers and duplicates

Wrapper test: a wrapper adds a boundary, invariant, composition, translation, lifecycle, or a narrower contract (`.claude/rules/architecture.md:165-168`). Kind files are the table in `.claude/rules/architecture.md:15-40`.

`cloneRegression` adds the version-1 invariant and an error translation (`src/core/cloners.ts:13-29`). `predictCosts` adds the log-millisecond conversion and the venue choice (`app/core/inferers.ts:8-23`). `CostEngine.execute` adds `isCostWork` and `CostError` around `validate` and `reason` (`app/core/CostEngine.ts:15-22`). `createBrowserExecutor` adds the `Worker` presence check (`app/browser/factories.ts:6-9`). Those add a boundary or a translation.

`CostEngine.destroy` returns `this.#reason.destroy()` (`app/core/CostEngine.ts:24-26`). `CostNodeExecutor.destroy` returns `this.#queue.destroy()` (`app/server/executors/CostNodeExecutor.ts:40-42`). Each method is a one-to-one forward. The classes around them add the workload check and the partition.

`isCostWork` runs in `CostEngine.execute` (`app/core/CostEngine.ts:16-17`), `CostBrowserExecutor.execute` (`app/browser/executors/CostBrowserExecutor.ts:29-30`), and `CostNodeExecutor.execute` (`app/server/executors/CostNodeExecutor.ts:24-25`). `serveWorker` receives the same guard as `input` (`app/server/CostNodeWorker.ts:12`). `isCostRequest` includes `isCostWork` (`app/core/validators.ts:35-36`).

The tie rule `inline` when `inline <= worker` is in `predictCosts` (`app/core/inferers.ts:23`) and `predictCostFormula` (`app/core/helpers.ts:340`).

`CostStudy.#train` repeats rate 0.03, seed 20261102, and decay 0.0001 (`app/core/CostStudy.ts:163-165`) beside `REGRESSION_DEFAULTS` (`src/core/constants.ts:9-11`).

Both executors split with `partitionCostWork` and `COST_WORKERS`, then concatenate partition results (`app/browser/executors/CostBrowserExecutor.ts:31-43`, `app/server/executors/CostNodeExecutor.ts:27-33`). Both worker entries own one `CostEngine` and execute the same work (`app/browser/executors/CostBrowserWorker.ts:5-23`, `app/server/CostNodeWorker.ts:5-12`). Both hosts construct `CostStudy` and walk its events: the session writes a snapshot (`app/browser/CostSession.ts:50-58`); the command writes JSON lines and, on `complete`, an optional file (`app/server/CostCommand.ts:30-56`).

`reportCostFailure` is the only function in `app/server/handlers.ts` (`app/server/handlers.ts:2-4`). The kind table places request handlers in `handlers.ts` (`.claude/rules/architecture.md:31-32`). This function writes `process.stderr` and sets `process.exitCode`. `app/server` has no `helpers.ts`. No class file in the read set declares a module-scope function.

## 5. Tests

Authored tests use real implementations. Searches of `tests/src`, `tests/app`, and `tests/studies` found no `vi.mock`, `spyOn`, `vi.fn`, or fake timers. Waits come from `@orkestrel/test` (`tests/app/browser/CostApplication.test.ts:2`, `tests/setup.ts:2`). `tests/guides.test.ts:77` uses `setTimeout` inside the transcribed fit example.

`tests/setup.ts` holds regression fixtures and calls `waitForDelay` (`tests/setup.ts:56-59`). `tests/setupBrowser.ts` mounts the shipped HTML and `CostApplication` (`tests/setupBrowser.ts:22-29`). `tests/setupServer.ts` builds `CostNodeExecutor` on the built server worker (`tests/setupServer.ts:34-36`). `tests/setupStudy.ts` is the allowed study harness (`.claude/rules/tests.md:241-243`). `tests/setupDecisions.ts` exports `buildDecisionRows` (`tests/setupDecisions.ts:5-19`) and `tests/app/core/helpers.test.ts:3` imports it. The allowed setup-module list ends at `setupStudy` and `setupDistribution` (`.claude/rules/tests.md:221-249`). `setupDecisions` is outside that list.

Coverage by project:

- `src/core`. Guards, clones, affine and scale, finite-difference gradient, option bounds, predict and restore, abort, isolation, empty and ragged samples (`tests/src/core/validators.test.ts:5`, `tests/src/core/cloners.test.ts:4`, `tests/src/core/helpers.test.ts:19`, `tests/src/core/Regressor.test.ts:16`, `tests/src/core/RegressionTrainer.test.ts:10`). `computeRegressionWeight` and `buildRegression` have no test that names them. `RegressionFit` has no mirrored file. The barrel test expects `RegressionFit` absent (`tests/src/core/index.test.ts:5-10`).
- `app/core`. Workload grid, partition, median, parity, threshold, OLS, replay totals, engine results, guards, and one `predictCosts` overflow (`tests/app/core/helpers.test.ts:21`, `tests/app/core/CostEngine.test.ts:4`, `tests/app/core/validators.test.ts:13`, `tests/app/core/inferers.test.ts:6`). `CostStudy` is covered from `tests/app/server/integration.test.ts:13`, which is the server project.
- `app/browser`. Chart shapes, inspection parsing, pagehide and abort, a full study through the page, paging, and invalid inspection (`tests/app/browser/CostChart.test.ts:4`, `tests/app/browser/parsers.test.ts:5`, `tests/app/browser/CostApplication.test.ts:5`, `tests/app/browser/integration.test.ts:24`).
- `app/server`. Command parsing, real worker parity and abort, training-only scales, six policies, frozen result (`tests/app/server/parsers.test.ts:4`, `tests/app/server/executors/CostNodeExecutor.test.ts:5`, `tests/app/server/integration.test.ts:13-160`).
- `studies`. One sealed run of the curve study and score totals (`tests/studies/regression.test.ts:13-80`). `npm test` does not invoke `test:studies` (`package.json:51`).
- `src/styles`. The built sheet’s first rule is the layer order (`tests/src/styles/index.test.ts:5-18`).

Mirrored-test gaps, with the law’s exemptions for `constants.ts`, barrels, error definitions, and `types.ts` (`.claude/rules/tests.md:56`):

- `src/core/RegressionFit.ts` has no `tests/src/core/RegressionFit.test.ts`. Trainer tests call `fit` (`tests/src/core/RegressionTrainer.test.ts:18`).
- `src/core/errors.ts` has no own file. `isRegressionError` is asserted in `tests/src/core/Regressor.test.ts:60-70`.
- `app/core/CostStudy.ts` has no `tests/app/core/CostStudy.test.ts`.
- `app/core/errors.ts` has no own file. `isCostError` is asserted in `tests/app/core/validators.test.ts:87-90`.
- `app/browser/CostSession.ts`, `app/browser/factories.ts`, `app/browser/executors/CostBrowserExecutor.ts`, `CostBrowserJob.ts`, `CostBrowserWorker.ts`, and both `main.ts` entries have no mirrored file. `CostApplication` tests construct the session and the executor by starting the page (`tests/app/browser/CostApplication.test.ts:9`).
- `app/server/CostCommand.ts`, `app/server/CostNodeWorker.ts`, `app/server/handlers.ts`, `app/server/main.ts`, and `app/server/workers/main.ts` have no mirrored file. The executor test uses the built worker (`tests/setupServer.ts:34-36`). The index test only checks `typeof` (`tests/app/server/index.test.ts:5-9`).
- Style partials `_tokens.scss`, `_document.scss`, `_study.scss`, and `_presentation.scss` have no mirrored test. `tests/src/styles/index.test.ts` reads the built bundle.

## 6. Dead or stale code

`computeRegressionWeight` is called only from `buildRegression` in the same file (`src/core/helpers.ts:136`, `src/core/helpers.ts:155`). It is barrel-exported and has no other caller. `buildRegression` is called from `RegressionFit` (`src/core/RegressionFit.ts:15`).

Branches whose local caller cannot arrive:

- `CostBrowserExecutor` throws on the first rejected job, then the `flatMap` still has an empty-array arm for a rejected outcome (`app/browser/executors/CostBrowserExecutor.ts:41-43`).
- `partitionCostWork` returns at most `count` nonempty partitions (`app/core/helpers.ts:89-96`). The executor passes `this.#workers.length`, so `this.#workers[index] === undefined` does not occur (`app/browser/executors/CostBrowserExecutor.ts:31-34`).
- `#measure` always pushes both venues in `order`, so the missing-trial throw does not occur (`app/core/CostStudy.ts:136-148`).
- The trainer yields epoch 0 and at least one step when epochs are at least 1 (`src/core/RegressionTrainer.ts:52-59`, `src/core/helpers.ts:44-45`). `COST_EPOCHS` is 160 (`app/core/constants.ts:49`). The missing-artifact throw in `#train` does not occur on that generator (`app/core/CostStudy.ts:179-181`).
- `fitCostRule` always seeds two fixed rules after `readCostTraining` has returned a nonempty list, so the missing-candidate throw does not occur (`app/core/helpers.ts:275-296`).
- `computeCostMedian` already refused an empty list, so `ordered[middle] === undefined` does not occur (`app/core/helpers.ts:115-122`).
- `summarizeCostSelections` already refused an empty selection list, so the missing-percentile throw does not occur (`app/core/helpers.ts:185-204`).
- `cloneRegressionSamples` already refused an empty list, so `owned[0] === undefined` does not occur (`src/core/cloners.ts:41-54`). The unequal-width arm of that condition remains reachable.
- A completed `CostResult` from `CostStudy` always includes a `dense` metric (`app/core/CostStudy.ts:102-108`). `CostSession` stores that result only on `phase: 'complete'` (`app/browser/CostSession.ts:107-117`). The verdict text for a missing dense metric has no path from that result (`app/browser/CostApplication.ts:446-455`).

No file under `src/`, `app/`, or the authored tests in scope imports `reports/`. The studies harness writes a directory the caller passes and seals it (`tests/setupStudy.ts:362-436`, `tests/studies/regression.test.ts:15-20`). `buildRegressionStudyTarget` builds inert grader evidence (`tests/setupStudy.ts:472-518`). Nothing in the read set exists only to reprint a file under `reports/`.

## 7. Unknowns

Whether `createNodeWorker` runs `input: isCostWork` on the caller before `enqueue` returns. The guide says the structured-clone boundary is narrowed by `input` and `result` (`worker.md:17-19`) and does not say the caller-side failure type. Compared files: `app/server/executors/CostNodeExecutor.ts:12-29` and `worker.md:17-19`. The package source was not opened. Network and a sibling checkout of `@orkestrel/worker` were out of bounds.

Whether `@orkestrel/contract` exports a deep `Object.is` walk outside the helper tables in `contract.md:212-258`. Compared files: `app/core/helpers.ts:153-177` and that guide section.

`reports/` was not opened. No read-set module references it, so this pass cannot say whether a file there is the sole consumer of a symbol.

## Deviation

Every file named for a full read was present. The installed guide directory was present, including `contract.md`, `reason.md`, `worker.md`, `pool.md`, `queue.md`, `budget.md`, `abort.md`, `timeout.md`, `emitter.md`, `study.md`, `table.md`, and `test.md`. `vite.config.ts` and the long SCSS sheets were characterized from the project list, tokens, and layer entry, as the brief’s “read enough” clause allows. No full-read file was missing.
