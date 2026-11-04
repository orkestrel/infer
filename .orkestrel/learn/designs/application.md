# Execution-cost study

> The browser application this design describes was removed at the user's word (`plan.md` O23). This stays as the record of what was built. The server, worker, and commands it names left in `a6a25c4`, and that commit's parent, `bcf4813`, holds them, so its run sections and build claims describe that parent and not this tree.

Moved unchanged from commit `87a6463`. Its status sentences and links describe that commit; `plan.md` § State holds the state.

The application asks whether a small local predictor can choose the cheaper execution location for a known workload. It runs a quantitative `reason` evaluation over the same subjects inline and across two workers, then fits cost from the measured rows. The first result is evidence about this workload and this host.

## Research revision status

The application now includes fitted threshold and affine controls, per-case decisions and regret summaries. Completed exports are version 2; scalar artifacts remain version 1. The restored full application and locked gates still need to run for this revision. [reports/revision.md](reports/revision.md) records the narrower checks performed here.

## Run the application

After installing the locked dependencies, start the browser application:

```sh
npm ci
npm run dev
```

Open the URL Vite prints. Select **Start study** to collect measurements and train both models. The application has no remote inference service, account, or model download. Vite serves the application and its worker module during development.

The visual controls have these roles:

| Control or view            | Behavior                                                                                                    |
| -------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Start study                | Creates fresh workers and starts one complete study.                                                        |
| Abort                      | Cancels the active study, disposes its workers, and retains completed observations for inspection.          |
| Execution chart            | Compares measured inline and worker elapsed times.                                                          |
| Training chart             | Shows normalized mean half-squared loss for each model.                                                     |
| Policy comparison          | Compares fixed routes, fitted threshold/formula, linear and dense choices using regret.                        |
| Subjects / Factors / Model | Selects a workload and fitted model for prediction inspection.                                              |
| Predict cost               | Predicts both routes within the measured grid and identifies the cheaper estimate.                          |
| Export result              | Downloads the completed report and model artifacts, or a clearly labeled partial report after interruption. |
| Observations               | Shows the workload split and measured timings in a paginated table.                                         |

Keep the tab visible, close unrelated heavy workloads when possible, and repeat the experiment before interpreting a small difference. Browser scheduling and timer precision affect short measurements. The empty state has no illustrative timing data.

For the production browser build, use these commands:

```sh
npm run build:app:browser
npm run preview
```

Serve the built files over HTTP. Opening the HTML through a file URL does not provide the module-worker environment.

## Run the Node study

The Node application uses the same workload recipe, features, split, learner, and evaluation method. Build its command and worker entry before running it:

```sh
npm run build:app:server
npm run serve -- --output tmp/studies/node-study.json
```

The command prints measurement progress and a completed summary. The optional output path receives the complete JSON report, with parent directories created as needed. The command replaces an existing file at that path. Run `npm run serve -- --help` for the accepted argument form. Use Ctrl+C to cancel and release the workers.

The example uses a local scratch output path. Keep the delivered reports under `reports/` intact, and choose a distinct output filename for each collection session you retain.

The Node application is a command, not an HTTP inference service. Browser and Node studies run independently. Their models retain the same representation, but a timing model fitted on one host has not been validated on another host.

## Follow the experiment

The default recipe is fixed in the private application's constants. It makes the training and evaluation populations inspectable before a run:

| Setting                      | Value                                          |
| ---------------------------- | ---------------------------------------------- |
| Subject counts               | 8, 32, 64, 128, 256                            |
| Factor counts                | 4, 12, 24                                      |
| Workloads                    | 15 distinct subject-count/factor-count pairs   |
| Repetitions                  | 3 paired measurements per workload             |
| Worker pool                  | 2 workers                                      |
| Training counts              | 8, 32, 128                                     |
| Held-out counts              | 64, 256                                        |
| Training rows                | 18 scalar observations: 9 workloads × 2 routes |
| Evaluation rows              | 6 paired workloads                             |
| Linear parameters            | 6 fitted coefficients, including bias          |
| Dense parameters             | 57 fitted coefficients, including biases       |
| Dense architecture           | 5 inputs → 8 tanh units → 1 scalar output      |
| Training                     | 160 full-batch epochs per architecture         |
| Learning rate / decay / seed | 0.03 / 0.0001 / 20261102                       |

The application performs the following sequence:

1. It creates a reusable inline reason engine and a two-worker executor. A small untimed workload starts the workers and checks result parity.
2. It builds a deterministic quantitative workload. Both routes receive equivalent subject and definition values.
3. It measures complete inline and worker calls, alternating which route runs first. Worker elapsed time includes dispatch, structured cloning, worker execution, and returned results. Initial worker startup is outside the timed samples.
4. It compares the complete result structures. A mismatch stops the study; a partial or mismatched response is not a training target.
5. It retains every paired duration and aggregates each route with the median of its three repetitions.
6. It fits the linear and dense models and the threshold/formula controls using only the declared training workloads. The held-out count of 64 tests an unseen intermediate size; 256 tests beyond the maximum training count of 128.
7. It replays route choices on the held-out workload timings and adds each fitted policy's measured decision overhead, with the different timing regions described below.
8. It emits a completed report and disposes the engines and workers.

The five features describe workload size and route interaction:

```text
log1p(subjects)
log1p(factors)
worker
worker × log1p(subjects)
worker × log1p(factors)
```

The target is `log1p(milliseconds)`. The shared learner fits feature and target normalization on the training population. The application transforms predictions back to nonnegative milliseconds and selects the smaller estimated cost. The route feature allows one scalar model to estimate both execution locations.

## Controls and report version

Threshold and formula controls use training rows only. Thresholds admit fixed policies and both boundary orientations. Formula coefficients fit milliseconds against subjects times factors separately for each route. See [MODEL.md](MODEL.md).

Policy bars display total regret. Reports retain selected total time, route regret, selector overhead and individual choices, with mean, median, nearest-rank p95 and maximum regret. On the small holdout, p95 equals maximum. Fixed policies have zero modeled overhead; controls time in-memory selection; linear/dense timing still includes predictor construction and artifact validation/copying. Do not confuse these regions.

Version-2 exports include descriptive protocol metadata and fitted controls. They do not implement a semantic registry, calibration or unknown-report importer. Existing reports remain version 1.

## Interpret the comparison

The policy table is a paired replay. A selected route receives its already measured held-out median, plus the measured decision overhead for a fitted policy. For linear/dense models that region includes construction, artifact validation/copying, features and both predictions. For threshold/formula controls it includes in-memory selection only. Fixed routes have zero modeled overhead. The regret is its excess over choosing the faster recorded route for each workload. A correct choice selects that faster recorded route; small differences can reverse between runs.

This method answers whether the model's choices fit the observed cost surface. It does not measure a live learned scheduler end to end. It also excludes worker startup from the route samples, model training from policy totals, and any network transport to another machine. The whole-study duration includes the experiment, and does not mean the model's per-decision latency.

Always-inline and always-worker are the fixed baselines. A model that always picks inline can match the inline route choices while losing overall because its prediction adds overhead. That result supplies no case for deploying a learned selector. Keep the simpler route when it wins.

The dataset is deliberately small and uses one generated quantitative workload family. The recipe does not establish transfer to arbitrary `reason` definitions, agent tools, interpreters, different hardware, cold starts, contention, or mobile devices. The exported predictions are point estimates, with no calibrated confidence or statistical interval. Three repetitions expose raw variation; they do not establish a stable latency distribution.

The prediction inspector accepts only the measured grid. Even a valid model artifact does not prove that a different feature recipe, host, or deployment matches the training conditions. Preserve the feature order and host profile beside any saved artifact.

## Understand the boundaries

The project uses one package with the following boundaries:

| Location                | Owns                                                                             | Depends on                                           |
| ----------------------- | -------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `src/core`              | Fitting, immutable regression artifacts, inference, and numerical validation     | `@orkestrel/contract` for guarded boundaries         |
| `app/core`              | Reason workload recipe, paired measurement, training split, features, and replay | Core learner and `@orkestrel/reason`                 |
| `app/browser/executors` | Browser worker messages, lifecycle, and abort handling                           | Browser Worker APIs and shared application contracts |
| `app/browser`           | Controls, session state, SVG charts, and export                                  | Shared application and browser executor              |
| `app/server`            | Node command, worker lifecycle, and file output                                  | Shared application and `@orkestrel/worker/server`    |
| `src/styles`            | Tokens, Sass layers, responsive layout, and motion preferences                   | Browser CSS                                          |

The browser bridge is application code because this dependency version exposes the required Node worker host through its server entry. It does not invent a published browser API for the worker package. The core learner has no filesystem, DOM, Worker, Node, or network import. The application selects the host adapter at its entry point.

The shared worker message guards use `@orkestrel/contract` for exact plain envelopes, complete arrays, and contained guard failures. They refuse missing array elements, inherited envelope fields, unexpected envelope keys, unreadable values, and more than 512 subjects. The subject limit is checked before element traversal. These checks apply to the private application protocol.

The package name is a local working name, and this archive has not been published to npm. Its manifest follows Scaffold’s library layout. The application exercises the learner through source aliases; the package build emits ESM and CommonJS library entries with declarations.

## Verify the project

Run formatting, lint, type checking, build, and tests in sequence:

```sh
npm run format:check
npm run lint:check
npm run check
npm run build
npm test
npm run test:distribution
```

The real Node worker tests require the compiled worker entry, which the build command produces. The standard server build emits the command. Its npm postbuild hook uses the [worker build configuration](configs/vite.worker.config.ts) to emit the worker beside it, without changing Scaffold's owned server wrapper.

Browser suites require a Chromium installation. Install the matching Playwright browser through the existing dependency:

```sh
node node_modules/playwright/cli.js install chromium
```

Alternatively, set `PLAYWRIGHT_EXECUTABLE_PATH` to a compatible installed Chromium executable using your shell or editor's environment configuration. The generated browser resolver also supports a Playwright connection endpoint or browser channel; see [browser configuration](configs/browsers.ts).

The focused commands correspond to these contracts:

| Command                     | Evidence                                                                           |
| --------------------------- | ---------------------------------------------------------------------------------- |
| `npm run test:src:core`     | Numerical training, gradients, validation, immutable snapshots, and abort behavior |
| `npm run test:app:core`     | Workload recipe, split, features, result parity, and replay calculations           |
| `npm run test:app:server`   | Actual compiled Node workers and command boundaries                                |
| `npm run test:app:browser`  | Actual browser controls and worker execution                                       |
| `npm run test:journey`      | Desktop and compact application journeys                                           |
| `npm run test:src:styles`   | Built Sass layer behavior                                                          |
| `npm run test:guides`       | Public API, doc block, signature, method, and executable-example parity            |
| `npm run test:distribution` | Packed-package imports and declarations in an isolated consumer                    |

The distribution suite accesses the npm registry to install the packed local package. Its release mode treats an unreachable registry as a failure. The learner and application run without a registry after dependency installation.

The independent numerical comparison uses the `@orkestrel/study` development dependency. Run it explicitly with `npm run test:studies`; Scaffold excludes that suite from ordinary gates. See the [learning comparison guide](STUDY.md) for the fixed three-arm experiment, separate grading, and saved result. Its curve, four-unit network, and epoch counts do not change the execution-cost recipe in this application.

## Extend the first use case

For a different operation, replace the private workload recipe and executor while preserving the learner. Record actual input sizes, define result equivalence before measurement, and split by workload family or collection session. Measure cheap fixed and analytic rules before accepting the learned model's added cost.

For an `agent` harness, collect costs at the deterministic tool-execution boundary first. A later integration can ask the cost model to choose among already permitted, semantically equivalent routes. Keep tool selection, argument validation, authorization, and side effects in the harness. A cost estimate supplies no evidence that two operations are interchangeable.

For `interpret` or another Orkestrel package, start a separate workload family with an explicit correctness check and its own held-out population. A package name alone is not a predictive feature. The shared model artifact can travel between environments; a host's cost observations remain local evidence until transfer is tested.

The next experiment establishes a broader workload population with a plausible route crossover and compares fixed, threshold, and learned choices across independent sessions. If that evidence supports a learned candidate, freeze it for a live scheduler trial that includes all selection costs and compares complete results. See the [handoff](HANDOFF.md#continue-the-experiment) for the sequence and the [research decisions](RESEARCH.md) for its rationale.
