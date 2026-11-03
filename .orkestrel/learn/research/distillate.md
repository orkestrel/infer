# Absorbdocs distillate

Read from the delivered documents at commit `87a6463`. Every `file:line` citation resolves there through `git show 87a6463:<file>`. The two copies of the supplied report are byte-identical at that commit, and `research/report.md` holds those bytes. Claims are what the documents say; `research/code.md` reads the source.

## 1. Jev

Defining sentence, from the supplied report: "TypeSafe describes Jev as accepting state and producing structured decisions with calibrated probabilities" (`deep-research-report.md:7`). The same sentence says the published performance claims are vendor claims, not evidence that the architecture can be reproduced locally, and that the interface idea is what is relevant (`deep-research-report.md:7`).

The report's product shape for that idea is "state + typed candidates → calibrated distribution/score → application-owned selection or abstention" (`deep-research-report.md:13`). It contrasts a decision model, which distributes probability or utility over legal alternatives, with generation, which asks what string comes next (`deep-research-report.md:42`). Software keeps the closed set of allowed actions (`deep-research-report.md:42`, `deep-research-report.md:423`).

What the documents say the project takes from that idea:

- Typed questions and structured answers, with ordinary software controlling action (`RESEARCH.md:29`, `deep-research-report.md:7`).
- A later local adapter may implement the agent judge contract only for a declared supported task (`RESEARCH.md:31`, `PLAN.md:48`, `deep-research-report.md:349`).
- Task, features, weights, candidate labels, calibration, and refusal all belong to model identity; a protocol string is not enough (`RESEARCH.md:31`, `PLAN.md:55`, `deep-research-report.md:164`).
- A cost model belongs inside a deterministic tool handler unless a separate probability-learning task has been trained (`RESEARCH.md:31`, `PLAN.md:47`, `deep-research-report.md:386`).
- Low confidence, an unsupported task, bad features, a host mismatch, or calibration failure should abstain (`deep-research-report.md:423`).

What the documents say the project rejects or withholds:

- The current prototype is not that product. It estimates elapsed milliseconds from numerical features, cannot understand arbitrary questions, and has no calibrated semantic probabilities (`RESEARCH.md:29`). The cost regressor "is not a Jev-like semantic probability model" (`HANDOFF.md:35`). The model does not create routes, authorize side effects, understand language, infer intents, or emit calibrated probabilities (`MODEL.md:66`).
- Vendor interface descriptions are not evidence of a tiny locally reproducible architecture (`RESEARCH.md:33`, `research/sources.md:9`).
- Structural compatibility with a choice question is not semantic compatibility (`RESEARCH.md:31`, `deep-research-report.md:384`).
- Negative predicted costs must not be turned into softmax "confidence" (`RESEARCH.md:61`).
- The supplied report's sample APIs are illustrative, not canonical (`research/sources.md:16`).

Spellings:

- `Jev` in the supplied report (`deep-research-report.md:7`), the applied note (`RESEARCH.md:27`), and the handbook rendering of that note (`HANDBOOK.html:152`).
- `Jev-like` in the handoff (`HANDOFF.md:35`).
- `jev`, in quotation marks, in the superseded note, where the user named Handwired and "jev" and no repository or article in that session identified it (`reference/RESEARCH-before-revision.md:11`). That note says no technical claim there depends on an assumed identity (`reference/RESEARCH-before-revision.md:11`). The later note says the preceding handoff left "Jev" unresolved, and that in the supplied report and this revision it means TypeSafe's Jev, checked against the official introduction (`RESEARCH.md:33`).

The two notes cite different official URLs. The applied source table uses `https://docs.typesafe.ai/introduction` (`research/sources.md:9`). The supplied report's source list uses `https://typesafe.ai/blog/introducing-system-one-models-and-jev` (`deep-research-report.md:567`).

## 2. The idea

Against the assignment's statement of the owner's idea — an environment-agnostic model, made and trained in TypeScript, using the necessary `@orkestrel` packages, mainly a lightweight decision model similar to Jev, leaning on strict types — the documents agree on the lifecycle and the ecosystem, and they are more specific about the first task. They also say the code that exists is a scalar cost regressor plus an application policy, not yet the Jev-shaped probability model.

### Where the documents agree with that idea

The applied note states the intent as small, focused, fast models through a complete JavaScript/TypeScript lifecycle: data preparation, training, testing, artifact export, loading, and use; a host-independent numerical mechanism; browser and server capabilities only through explicit seams; Orkestrel as the ecosystem; the earlier inference repository not a dependency (`RESEARCH.md:9`). Type strictness makes inputs, outputs, supported tasks, and failure states explicit, and does not make a learned answer correct, a probability calibrated, or an action authorized (`RESEARCH.md:11`).

The superseded note records the same direction from the user: fast decisive models, a browser-capable implementation, an environment-independent core, explicit seams, Orkestrel alongside `agent`, `reason`, and `interpret`, a small MVP, Scaffold conventions, real tests through `study`, and enough documentation to continue (`reference/RESEARCH-before-revision.md:7`). It records that the user chose to replace the legacy inference repository rather than preserve its architecture (`reference/RESEARCH-before-revision.md:9`), and named Handwired and "jev" as inspiration (`reference/RESEARCH-before-revision.md:11`).

The supplied report's title frames the work as translating modern ML and LLM patterns into a portable TypeScript runtime (`deep-research-report.md:1`). Its strongest direction is a small typed decision-model capability that learns bounded functions and returns distributions, scores, or estimates that ordinary Orkestrel code can inspect and act upon, not a miniature general-purpose LLM (`deep-research-report.md:5`). The working package name it suggests keeping until a fleet-name review is `@orkestrel/learn` (`deep-research-report.md:11`). The application guide says the package name is a local working name and the archive has not been published (`APPLICATION.md:141`). The learner guide says the public import is `@orkestrel/learn` and the workspace is an unpublished working package (`guides/learn.md:7`).

### Where they are more specific, and where the current tree is said to drift

The report says the first model should be more ambitious than predicting "inline or worker": a general bounded-choice cost model, with execution placement as the first adapter, predicting utility or cost of a supplied legal set rather than encoding those choices into the architecture (`deep-research-report.md:13`). The first application can rank `inline`, `worker`, and eventually `server`; a second can rank evidence passages, supported recipes, or eligible actions (`deep-research-report.md:13`).

The documents that describe the tree say something narrower. The package exports scalar regression. The application evaluates a fitted regressor for each legal route and chooses the smaller estimated elapsed time. "This is a decision system composed around a cost model, not a trained probabilistic choice model" (`MODEL.md:3`). The application asks whether a small local predictor can choose the cheaper execution location for a known workload (`APPLICATION.md:3`). The first result is evidence about this workload and this host (`APPLICATION.md:3`). Bounded typed decision learning is called the direction, while candidate semantics and calibration need real consumers and data (`HANDOFF.md:35`).

The report also recommends plain JavaScript typed arrays as the reference path for tiny linear, tree, and MLP predictors (`deep-research-report.md:298`). The model note says the implementation uses ordinary JavaScript number arrays and numbers, and that this corrects the report's shorthand about typed-array math: the TypeScript contracts are strict, but the numerical arrays are ordinary arrays (`MODEL.md:34`).

### What it decides

For the recommended primitive, the input is typed application state plus a closed candidate set, and the output is a calibrated distribution or score, then application-owned selection or abstention (`deep-research-report.md:13`, `deep-research-report.md:150`). The model core should know only numerical feature vectors (`deep-research-report.md:164`). The model never creates the candidate set and never grants authority (`deep-research-report.md:423`).

For the implemented study, the decision is which of two routes is cheaper for a quantitative `reason` workload: inline, or across workers (`APPLICATION.md:3`, `APPLICATION.md:101`). Outputs are time estimates, not probabilities (`START-HERE.txt:12`). The five features are `log1p(subjects)`, `log1p(factors)`, a worker indicator, and the two worker interactions; the target is `log1p(milliseconds)` (`MODEL.md:10`, `APPLICATION.md:94`). Predictions are inverse-scaled, passed through `expm1`, and clipped to nonnegative milliseconds; the application selects the smaller estimate (`MODEL.md:14`, `APPLICATION.md:102`).

Held-out accounting: best is the lower observed route median; total cost is the selected median plus measured selector overhead; total regret is that cost minus best; route regret excludes selector overhead; an exact observed tie counts either route as correct (`MODEL.md:58`). Summaries keep total, mean, median, nearest-rank p95, and maximum regret (`MODEL.md:60`). With six held-out rows, nearest-rank p95 equals the maximum, and that is descriptive, not a population-tail estimate (`MODEL.md:60`).

### Candidate families and the ruling on each

The supplied report's table (`deep-research-report.md:33`):

| Family | Ruling in the report |
| --- | --- |
| Linear / logistic | Mandatory baseline. Keep it if it wins (`deep-research-report.md:34`). |
| Small MLP | Primary neural candidate. About one hidden layer, not a framework (`deep-research-report.md:35`). |
| Compact tree ensemble | Highest-priority addition after the current MLP (`deep-research-report.md:36`). |
| Tiny transformer / encoder | Later experiment only (`deep-research-report.md:37`). |
| Retrieval plus a small scorer | Promising second stage; retrieval is charged to end-to-end cost (`deep-research-report.md:38`). |
| Small pretrained encoder plus a linear head | Bridge to language tasks, not the first core model (`deep-research-report.md:39`). |
| Generative SLM/LLM | Out of scope until bounded models hit a capability ceiling (`deep-research-report.md:40`). |

Fit order in the report: a deterministic heuristic, then a linear model, then a small MLP, then a compact tree ensemble; do not tune on the test set (`deep-research-report.md:203`). Tabular research is cited as a reason to compare trees rather than assume a neural model is best; TabM is said to concern its own ensemble design, which this project's plain eight-unit MLP does not inherit (`RESEARCH.md:37`, `research/sources.md:10`).

The applied revision says linear regression and a small tanh MLP remain the economical numerical baselines (`RESEARCH.md:37`). It adds two non-neural controls: a threshold that minimizes training route cost over fixed routes and both boundary orientations of subjects times factors, and an affine control that fits a separate least-squares line per route in milliseconds (`RESEARCH.md:39`, `MODEL.md:40`). Hidden width zero selects linear regression; width eight selects the dense model (`MODEL.md:30`). The linear fit has six trainable numbers; the dense fit has 57 (`MODEL.md:26`). Normalization statistics are artifact data, not trainable coefficients (`MODEL.md:26`).

The report's acceptance rule is that if the threshold or formula baseline matches the learned policy within noise, the baseline wins (`deep-research-report.md:232`). The plan says the same stop: if a fixed route or simple control matches within noise, keep it and stop expanding placement learning (`PLAN.md:19`). The handoff says to keep a simpler policy when it is equivalent or better (`HANDOFF.md:76`).

Handwired is treated as a complementary lesson: a fixed numerical program, CPU by default, GPU only where measured, and GPU can lose for small single instances (`deep-research-report.md:48`). The applied note says the package implements trained regression and does not implement Handwired's compiler (`reference/RESEARCH-before-revision.md:19`). No GPU backend is in this revision (`RESEARCH.md:54`, `CHANGELOG.md:23`).

### Artifact shape

The report proposes JSON first, with schema `orkestrel.learn`, version 1, and fields for identity, task (`regression`, `choice`, or `ranking`), feature names and normalization, a linear or network or tree model, optional calibration (`temperature`, `residual`, or `conformal`), provenance, and limits (`deep-research-report.md:234`, `deep-research-report.md:239`). Unknown keys, unknown schema or version, non-finite numbers, mismatched lengths, duplicate identifiers, bad probabilities, and unsupported task revisions should be rejected (`deep-research-report.md:290`). A later binary format may separate a JSON header from tensor bytes; GGUF is not adopted merely because earlier inference work used it (`deep-research-report.md:292`).

What the documents say exists: scalar Regression JSON remains version 1 and holds feature and target normalization plus hidden and output parameters (`MODEL.md:52`). It does not hold a complete semantic task identity, dataset hash, host profile, or calibration envelope (`MODEL.md:52`). Completed application reports are version 2 and carry descriptive protocol metadata, feature names, paired raw timings, split labels, fitted controls, both scalar artifacts, per-case choices, and regret summaries (`MODEL.md:54`, `APPLICATION.md:110`). The protocol string is not a cryptographic model identity (`MODEL.md:54`). No new report importer or unknown-JSON classifier is added (`MODEL.md:54`). Existing delivered cost reports remain version 1 (`APPLICATION.md:110`). The archived study files record `"version": 1` (`reports/node-study.json:2`, `reports/browser-study.json:2`).

The public artifact described by the learner guide is `{ version, features, target, hidden, output }` (`guides/learn.md:19`). Error codes are `INPUT`, `ARTIFACT`, `OPTIONS`, and `NUMERIC` (`guides/learn.md:17`). Limits are 64 features, 64 hidden units, 10000 epochs, and 10000 samples (`guides/learn.md:18`). Defaults are hidden 8, epochs 160, rate 0.03, seed 20261102, decay 0.0001 (`guides/learn.md:15`).

### Training and evaluation protocol

The report's lifecycle: collect features available before dispatch, eligible choices, and complete cost for each choice; randomize route order; repeat observations; do not train on information that appears only after the route runs (`deep-research-report.md:197`). Do not randomly split individual timing rows; split by workload family, repository, task family, session, time, or host (`deep-research-report.md:201`). Use at least train, calibration, and untouched test groups, and prefer a session-held-out test for timing (`deep-research-report.md:201`). Primary placement metric is regret, defined as selected cost minus the minimum eligible cost, reported as mean, median, p95, total, and the fraction within a tolerance (`deep-research-report.md:209`). Also report predictor, feature, parse, cold and warm load, memory, and artifact bytes (`deep-research-report.md:219`). Proposed gates include lower held-out total regret than always-inline, always-worker, the best fixed threshold, and a fitted analytic cost model; an advantage across separately collected sessions; overhead below the median improvement; portability of a frozen artifact within a declared tolerance; and the simplicity rule above (`deep-research-report.md:222`).

The implemented recipe, as the application guide states it: subject counts 8, 32, 64, 128, 256; factor counts 4, 12, 24; 15 workloads; 3 paired measurements; 2 workers; training counts 8, 32, 128; held-out counts 64 and 256; 18 training scalar observations; 6 paired evaluation workloads; 160 full-batch epochs; rate 0.03; decay 0.0001; seed 20261102 (`APPLICATION.md:64`, `MODEL.md:30`). The loss is mean half-squared error in normalized target units; weight decay affects updates, not displayed data loss; biases are not decayed (`MODEL.md:32`). Counts 64 and 256 are held out (`MODEL.md:30`). Held-out outcomes are not read while fitting the new controls (`MODEL.md:40`). The size-group holdout does not prove host or session transfer (`PLAN.md:15`). There is no calibration split (`RESEARCH.md:61`).

Policy comparison is a paired replay of already measured medians plus measured decision overhead, not a live learned scheduler (`APPLICATION.md:114`). Timing regions differ and are disclosed: fixed policies have zero modeled selector overhead; threshold and formula time in-memory selection; linear and dense timing still includes predictor construction, artifact validation and copying, features, and both predictions (`MODEL.md:62`, `APPLICATION.md:108`). Fitting and collection are excluded from per-decision totals (`MODEL.md:62`). A future reused-predictor benchmark must name a different region (`MODEL.md:62`).

The separate Study proof is a different experiment: the curve `2 * Math.tanh(1.4 * x - 0.3) + 0.5`, nine training inputs from -2 to 2, a 1-4-1 tanh network with 13 parameters, arms at 0, 220, and 880 epochs, rate 0.05, seed 12, decay 0, and an absolute-error limit of 0.15 (`STUDY.md:31`). Its curve, width, and epoch counts do not change the execution-cost recipe (`APPLICATION.md:181`, `STUDY.md:137`).

### Calibration and refusal

The report wants a dedicated calibration split; temperature or a monotone calibrator for classification; residual uncertainty or prediction intervals for cost; conformal prediction under its exchangeability assumptions; and selective prediction measured as coverage versus error (`deep-research-report.md:205`). It also says a model-emitted confidence field is not proof of correctness (`deep-research-report.md:207`). One proposed MVP question says error should decrease monotonically as the acceptance threshold rises (`deep-research-report.md:21`), and one proposed gate repeats that higher confidence thresholds reduce accepted-error rate (`deep-research-report.md:229`).

The applied documents reject that monotonic claim as a theorem. Raising a threshold need not improve empirical risk monotonically (`RESEARCH.md:65`). "Do not claim empirical monotonic risk as a theorem" (`PLAN.md:31`). Conformal coverage depends on its assumptions; changed hosts and timing sessions may violate exchangeability (`RESEARCH.md:63`, `PLAN.md:31`). The current study has no calibration split and no uncertainty estimator (`RESEARCH.md:61`). No risk, coverage, or confidence chart is added before calibration exists (`DESIGN.md:54`). The prediction inspector does not display fabricated confidence (`HANDOFF.md:45`).

Refusal, as proposed and not implemented: unsupported task, feature range, or host profile, with fallback left in application policy (`PLAN.md:29`, `deep-research-report.md:423`). The numerical core does refuse invalid numbers with coded errors and does not turn an invalid numerical result into a prediction (`guides/learn.md:75`). The browser refuses a subject count outside the measured grid (`DESIGN.md:206`, `reports/verification.md:63`). Worker message guards refuse missing elements, inherited fields, unexpected keys, unreadable values, and more than 512 subjects (`APPLICATION.md:139`). Those are boundary checks, not calibrated abstention.

### Host boundary

The report's rule: one artifact, one numerical meaning, host-specific execution outside core (`deep-research-report.md:296`). Core cannot import browser or server; browser and server cannot import each other (`deep-research-report.md:296`). A WebWorker is a responsiveness boundary, not automatically a speedup (`deep-research-report.md:316`). Node should use existing Orkestrel worker machinery rather than a new pool (`deep-research-report.md:318`, `PLAN.md:53`). WebGPU is optional and evidence-driven, and was a Candidate Recommendation as of September 2026 in the report's telling (`deep-research-report.md:320`). The applied source note says that status must be rechecked and must not be promoted into an implementation fact (`research/sources.md:22`).

The application guide's ownership table: `src/core` owns fitting, artifacts, inference, and numerical validation and depends on `@orkestrel/contract`; `app/core` owns the workload, measurement, split, features, and replay and depends on the learner and `@orkestrel/reason`; browser executors own worker messages; `app/browser` owns controls and charts; `app/server` owns the Node command and depends on `@orkestrel/worker/server`; `src/styles` owns presentation (`APPLICATION.md:126`). The core learner has no filesystem, DOM, Worker, Node, or network import (`APPLICATION.md:137`, `MODEL.md:66`). The same learner can run on different hosts, while a timing artifact is supported only by the workload and host that were measured (`reference/RESEARCH-before-revision.md:40`). A timing model fitted on one host has not been validated on another (`APPLICATION.md:58`). Browser and Node studies run independently (`APPLICATION.md:58`).

CPU-first is an implementation choice for this MVP, not a universal CPU-versus-GPU conclusion (`reference/RESEARCH-before-revision.md:40`).

### Six things the report says the MVP should prove before expanding

Learning beats deterministic and threshold baselines on held-out regret; predictor overhead is below the savings; uncertainty is actionable; the same frozen artifact matches in Node and browser; runtime, artifact, memory, and cold load are measured; and `contract`, `worker`, `study`, `reason`, `interpret`, and `agent` keep their existing jobs (`deep-research-report.md:15`). The key lesson is that prediction accuracy alone is not the target; report decision regret and complete elapsed cost (`deep-research-report.md:26`).

The revision's own statement of the question is whether a cheap learned decision improves a real Orkestrel operation after paying for features, loading, prediction, and selection (`RESEARCH.md:3`). Lower training loss alone does not answer it (`RESEARCH.md:3`). The plan's target is a small portable decision-learning capability that improves an Orkestrel operation, and the deliverable of this revision is a research revision, not a released scheduler (`PLAN.md:3`).

## 3. Recommended package and seams

These are proposals in the documents. They are not a description of the tree.

### Layout the supplied report draws

`src/core` would hold `types.ts`, `features.ts`, `linear.ts`, `network.ts`, `tree.ts` (after the MLP baseline), `train.ts`, `calibrate.ts`, `artifact.ts`, `predict.ts`, `metrics.ts`, and `index.ts` (`deep-research-report.md:57`). `src/browser` and `src/server` would hold optional `runner.ts` helpers (`deep-research-report.md:70`). `app/core` would hold `workload.ts`, `features.ts`, `policy.ts`, and `experiment.ts` (`deep-research-report.md:79`). `app/browser` would hold `study.ts`, `charts.ts`, `export.ts`, and `worker.ts` (`deep-research-report.md:86`). `app/server` would hold `measure.ts`, `train.ts`, and `worker.ts` (`deep-research-report.md:92`). `studies/` would hold `placement.study.ts`, `placement.json`, and later `ranking.study.ts` (`deep-research-report.md:98`). Guides would include `learn.md`, `artifact.md`, and `study.md` (`deep-research-report.md:109`). The report says not to split training, inference, artifacts, calibration, browser execution, datasets, and agent adapters into separate packages yet (`deep-research-report.md:52`).

### Type and function names the supplied report writes down

`ModelKind` = `'linear' | 'network' | 'trees'` (`deep-research-report.md:118`). `Feature`, `Example`, `Prediction` (optional `confidence`), and `Artifact` with schema `orkestrel.learn`, `task: TaskSpec`, `features: FeatureSpec`, `model: ModelSpec`, optional `calibration: CalibrationSpec`, and `provenance: Provenance` (`deep-research-report.md:120`). `DecisionInput<TState, TChoice>` and `Decision<TChoice>` with optional `choice`, `scores`, `confidence`, and `accepted` (`deep-research-report.md:150`). `LearnArtifact` version 1, plus the named variants `LinearArtifact`, `NetworkArtifact`, `TreeArtifact`, and `FeatureNormalization` (`deep-research-report.md:239`). Calibration kinds `'temperature' | 'residual' | 'conformal'` (`deep-research-report.md:267`). Task kinds `'regression' | 'choice' | 'ranking'` (`deep-research-report.md:250`).

Consumer sketch: `loadArtifact`, `createPredictor`, `predictor.predict`, and `select` with a `minimum` (`deep-research-report.md:428`). Training sketch: `train({ kind: 'network', ... })` then `calibrate` (`deep-research-report.md:445`). The sketch's example options are hidden 8, epochs 800, rate 0.01, seed 42 (`deep-research-report.md:449`). The report says to avoid a TensorFlow-like graph API, a generalized optimizer registry, and a tensor object until real consumers require them (`deep-research-report.md:461`).

`LocalJudge` implements `JudgeInterface` from `@orkestrel/agent`, with `LocalJudgeOptions` holding `id`, `artifact: LearnArtifact`, and `task: JudgeTaskInterface` (`deep-research-report.md:351`). `ask` checks the artifact against each question, adapts features, predicts probabilities, applies calibration and refusal, and returns `JudgeResult` (`deep-research-report.md:369`).

Study arm names the report lists: `baseline:inline`, `baseline:worker`, `baseline:threshold`, `baseline:formula`, `model:linear-v3`, `model:mlp-v5`, `model:trees-v1` (`deep-research-report.md:395`).

Chart exports the report names: `regret-by-policy.svg`, `risk-coverage.svg`, `prediction-observation.svg`, `decision-surface.svg`, `latency-waterfall.svg`, and PNG equivalents (`deep-research-report.md:526`). The UX flow it draws is Collect, Inspect, Train, Calibrate, Evaluate, Compare, Inspect failures, Export (`deep-research-report.md:530`).

### Seams the applied plan states

| Capability | Decision recorded in the plan |
| --- | --- |
| agent tool | Put a cost predictor inside a validated deterministic tool handler (`PLAN.md:47`). |
| agent `JudgeInterface` | Support only genuinely trained question semantics; refuse other questions (`PLAN.md:48`). |
| reason | Keep exact evaluation; learning may estimate cost or rank eligible definitions (`PLAN.md:49`). |
| interpret | Preserve synchronous extraction; async encoding is a separate stage (`PLAN.md:50`). |
| contract | Reuse exact guards, shapes, and ownership at untrusted boundaries (`PLAN.md:51`). |
| study | Execute real arms, seal evidence, grade separately; preserve failed and unknown results (`PLAN.md:52`). |
| worker | Reuse resources rather than building another pool (`PLAN.md:53`). |

The plan says this semantic envelope is not already implemented (`PLAN.md:55`). A reusable candidate API is planned and no universal API is shipped (`RESEARCH.md:22`, `CHANGELOG.md:23`). The smallest task or candidate contract would be introduced in `types.ts` only after a second consumer shows useful held-out outcomes, and fleet naming would be checked then (`PLAN.md:41`).

The report's integration rulings match that table: `reason` stays a deterministic evaluator (`deep-research-report.md:189`); `interpret` stays synchronous unless a new async consumer is explicit (`deep-research-report.md:191`); `contract` is the shape source and another validation DSL is avoided (`deep-research-report.md:187`, `deep-research-report.md:390`); `study` grades with `achieved`, `unsuccessful`, and `unknown` (`deep-research-report.md:392`).

Generation, if it ever enters, stays at the agent provider seam (`PLAN.md:61`, `deep-research-report.md:560`). ONNX, Transformers.js, WASM, and native runtimes are interoperability candidates, not dependencies added here (`PLAN.md:61`, `research/sources.md:20`).

## 4. Implemented versus proposed

Documents claim the following is present. This reading did not open the source files.

Claimed present:

- One unpublished package, `@orkestrel/learn`, with a host-independent scalar learner and a private cost application (`APPLICATION.md:141`, `guides/learn.md:7`, `reports/refinement.md:7`).
- Public regression surface named in the learner guide: `REGRESSION_DEFAULTS`, `REGRESSION_ERROR_BRAND`, `REGRESSION_ERROR_CODES`, `REGRESSION_LIMITS`, `Regression`, `RegressionError`, `RegressionErrorCode`, `RegressionEvaluation`, `RegressionGradient`, `RegressionOptions`, `RegressionSample`, `RegressionScale`, `RegressionSettings`, `RegressionStep`, `RegressionTrainer`, `RegressionTrainerInterface`, `RegressionUnit`, `RegressionYieldFunction`, `Regressor`, `RegressorInterface`, `buildRegression`, `cloneRegression`, `cloneRegressionSamples`, `computeRegressionAffine`, `computeRegressionGradient`, `computeRegressionLoss`, `computeRegressionWeight`, `evaluateRegression`, `fitRegressionScale`, `isRegression`, `isRegressionError`, `isRegressionSample`, `isRegressionScale`, `isRegressionUnit`, `resolveRegressionOptions` (`guides/learn.md:15`).
- Linear (6 coefficients) and dense 5→8 tanh→1 (57 coefficients) fits, full-batch, 160 epochs, rate 0.03, decay 0.0001, seed 20261102 (`MODEL.md:26`, `APPLICATION.md:75`).
- Fixed inline, fixed worker, a training-fitted threshold, a training-fitted affine formula, per-case decisions, regret summaries, version-2 completed exports, and version-1 scalar artifacts (`CHANGELOG.md:5`, `HANDOFF.md:15`, `MODEL.md:40`).
- Application areas: `src/core` scalar fitting; `app/core` workloads, features, controls, paired measurement, and replay; `app/browser` workers, controls, charts, and export; `app/server` Node command and worker adapter (`HANDOFF.md:23`).
- An on-demand `@orkestrel/study` comparison of the curve fixture, outside ordinary gates (`STUDY.md:9`, `APPLICATION.md:181`).
- Preserved historical cost reports, Study evidence, the lockfile, the manifest, and public core source, said to be byte-identical to the supplied ZIP (`CHANGELOG.md:15`, `reports/revision.md:41`).
- Direct-source checks for the revision: 21 passed on Node 22.16.0, a Chromium 144 pure-helper check, and a syntax transpile of 96 files with TypeScript 5.8.3 (`reports/revision.md:9`, `reports/verification-revision.json:3`).

Claimed unchanged by the revision: public core, manifest, dependencies, lockfile, prior measurements, and prior Study evidence (`HANDOFF.md:17`). No classifier, local judge, confidence estimator, tree, generator, or GPU backend was added (`HANDOFF.md:17`).

Deferred items and the trigger the documents give:

| Deferred item | Trigger or precondition the documents give |
| --- | --- |
| Locked Scaffold gates for this revision (format, lint, types, build, Vitest, Study, browser journeys, distribution) | Restore Node >=22.18 and npm >=11.6 and the unchanged lockfile, then run the command chain (`PLAN.md:7`, `HANDOFF.md:54`, `reports/revision.md:47`). The revision environment could not: npm 10.9.2 failed `devEngines` against `>=11.6.0`, and registry DNS was unavailable (`reports/verification-install.txt:3`, `reports/revision.md:13`). |
| Release-verified claim | Those gates pass on the revised source (`HANDOFF.md:5`, `reports/revision.md:47`). |
| A real route crossover and a useful decision population | Collect a workload where routes trade places, across independent sessions, without artificial delays (`PLAN.md:13`, `deep-research-report.md:548`). Keep reason as the correctness oracle (`PLAN.md:13`). |
| Keeping a learned placement policy | A claimed advantage survives independent evaluation with selector overhead and correctness checks (`PLAN.md:19`). Otherwise keep the simpler policy and stop (`PLAN.md:19`, `HANDOFF.md:76`). |
| Live scheduler trial | Only after that evidence, and the trial must include all selection costs and compare complete results (`APPLICATION.md:191`, `reference/RESEARCH-before-revision.md:56`). |
| Compact trees | After the decision population is informative (`PLAN.md:23`, `deep-research-report.md:550`). No tree is implemented in this revision (`PLAN.md:25`, `RESEARCH.md:21`). |
| Calibrated deferral | Separate train, development, calibration, and final-test populations; residual intervals or decision-margin rules; refusal for unsupported task, feature range, or host (`PLAN.md:29`). Acceptance is nontrivial coverage and acceptable risk on untouched data (`PLAN.md:33`). |
| Generic candidate API | One real second consumer with useful held-out outcomes, then the smallest contract in `types.ts` (`PLAN.md:35`, `RESEARCH.md:22`). |
| Evidence ranking | Reviewed labels; hold out repositories or task families; retrieval order remains the baseline; pairwise or listwise training only for a measured deficiency (`PLAN.md:39`). |
| Agent tool integration | Already permitted, semantically equivalent routes; the harness keeps validation, authority, and side effects (`APPLICATION.md:187`, `reference/RESEARCH-before-revision.md:58`). Not implemented (`reference/RESEARCH-before-revision.md:58`). |
| Agent judge adapter | Only for a task that was actually trained (`PLAN.md:48`, `RESEARCH.md:31`). |
| Interpret or another package | A separate workload family with its own correctness check and held-out population (`APPLICATION.md:189`). |
| Language models | Representative data that addresses the historical classifier's vocabulary and compositional failures; deterministic parsing and lexical baselines first; a frozen encoder or distillation only when cheap features plateau (`PLAN.md:59`, `RESEARCH.md:41`). |
| Generation | Only when required outputs cannot be bounded decisions plus code (`PLAN.md:61`, `deep-research-report.md:560`). |
| GPU, WASM, ONNX, Transformers.js, native backends | A measured whole-batch advantage, including initialization and transfers (`PLAN.md:61`, `RESEARCH.md:54`). The report says do not add WebGPU in the immediate experiment (`deep-research-report.md:548`). |
| Semantic artifact identity | A judge identity must bind task, features, labels, weights, calibration, and refusal (`PLAN.md:55`). Not implemented (`MODEL.md:52`, `PLAN.md:55`). |
| Warm-predictor benchmark | Must name a different timing region from the current totals (`MODEL.md:62`, `reports/verification.md:57`). |
| Risk/coverage chart and SVG/PNG chart exports | After calibration exists (`DESIGN.md:54`). The report's export names are proposals (`deep-research-report.md:526`). |
| Another numerical Study refinement | Declare the candidate and reserve confirmation inputs before running it (`STUDY.md:137`). |

The plan's handoff rule: promote a capability only with authoritative types, a real consumer, negative controls, independent evaluation, artifact semantics, and exact checks; keep unsupported proposals in the plan (`PLAN.md:65`).

## 5. Measured results

### Archived Node cost study

`reports/node-study.json`, version 1, method `paired-replay`, dated 2026-11-02T22:25:27.397Z, profile `Node v24.22.1 · linux x64 · parallelism 8 · start load 0.18, 0.35, 0.26`, whole-study duration 1805.4264620000001 ms (`reports/node-study.json:2`). Replay sums over six held-out workloads (`reports/verification.md:46`):

| Policy | Duration ms | Regret ms | Overhead ms | Correct |
| --- | --- | --- | --- | --- |
| inline | 36.00931599999984 | 0 | 0 | 6/6 (`reports/node-study.json:2095`) |
| worker | 110.503735 | 74.49441900000016 | 0 | 0/6 (`reports/node-study.json:2103`) |
| linear | 37.003515999999934 | 0.9942000000000917 | 0.9942000000000917 | 6/6 (`reports/node-study.json:2111`) |
| dense | 37.71791500000012 | 1.7085990000002766 | 1.7085990000002766 | 6/6 (`reports/node-study.json:2119`) |

Final normalized losses in that file: linear epoch 160, 0.03155049820849253 (`reports/node-study.json:1283`); dense epoch 160, 0.022502066380148622 (`reports/node-study.json:2088`). The verification note rounds the replay to 36.009, 110.504, 37.004, and 37.718 ms and says both learned policies chose inline on every held-out workload, so always-inline had the same routes with no selection overhead (`reports/verification.md:49`). It says that supports the fixed baseline for this recipe and does not support deploying a learned scheduler yet (`reports/verification.md:55`). It also states compact serialized dense artifacts of 1733 bytes for Node and 1735 bytes for the browser; those byte counts appear in that sentence and were not found as fields in the JSON (`reports/verification.md:59`). The same note says each file has 15 workload rows, 45 paired comparisons, and 322 loss observations (`reports/verification.md:44`).

### Archived browser cost study

`reports/browser-study.json`, version 1, method `paired-replay`, dated 2026-11-02T22:26:02.217Z, HeadlessChrome/156.0.0.0 on Linux, duration 3756.7999999970198 ms (`reports/browser-study.json:2`).

| Policy | Duration ms | Regret ms | Overhead ms | Correct |
| --- | --- | --- | --- | --- |
| inline | 35.29999998211861 | 0 | 0 | 6/6 (`reports/browser-study.json:2095`) |
| worker | 76.69999998807907 | 41.400000005960464 | 0 | 0/6 (`reports/browser-study.json:2103`) |
| linear | 36.29999998211861 | 1 | 1 | 6/6 (`reports/browser-study.json:2111`) |
| dense | 36.69999997317791 | 1.3999999910593033 | 1.3999999910593033 | 6/6 (`reports/browser-study.json:2119`) |

Final losses: linear epoch 160, 0.0724400322051458 (`reports/browser-study.json:1283`); dense epoch 160, 0.05453173589576489 (`reports/browser-study.json:2087`). The verification note rounds these to 35.300, 76.700, 36.300, and 36.700 ms (`reports/verification.md:49`). Learned policies again chose inline every time (`reports/verification.md:55`).

The verification note's conclusion for both runs: single-session examples from one Linux host; no live learned-policy trial; no calibrated confidence; Safari, Firefox, Bun, Deno, and physical mobile hardware were not exercised (`reports/verification.md:69`). Direct inspection of the built app completed measurement and both fits; subject count 9 was refused; held-out count 64 was accepted; a 390-pixel viewport had no horizontal overflow (`reports/verification.md:63`). Screenshots used for that inspection are not in the archive (`reports/verification.md:65`).

### Retrospective replay of the new controls

`reports/research-replay.json`, method `retrospective-route-only`, date 2026-11-03T09:30:01.774Z, runtime v22.16.0 (`reports/research-replay.json:2`). Overhead is "Not measured. Zero is used only to isolate historical route regret." (`reports/research-replay.json:5`). The limitation string says the data were already inspected and this is not fresh confirmation, a new hardware benchmark, or a live policy trial (`reports/research-replay.json:6`).

On the archived Node rows, threshold strategy is `fixed` / `inline` (`reports/research-replay.json:12`). Formula coefficients are inline offset 2.3209610335161557 and rate 0.002018271532493238, worker offset 11.878729605118831 and rate 0.0041389786538587004 (`reports/research-replay.json:16`). Inline, threshold, and formula each total 36.00931599999984 ms with regret 0 and 6/6 correct (`reports/research-replay.json:27`, `reports/research-replay.json:154`, `reports/research-replay.json:217`). Worker totals 110.503735 ms with regret 74.49441900000016 and 0/6 (`reports/research-replay.json:91`).

On the archived browser rows, threshold is again `fixed` / `inline` (`reports/research-replay.json:285`). Formula coefficients are inline offset 1.9861669694501987 and rate 0.0021316216165219175, worker offset 6.434125534005095 and rate 0.004939415206546678 (`reports/research-replay.json:289`). Inline, threshold, and formula each total 35.29999998211861 ms with regret 0 and 6/6 (`reports/research-replay.json:301`, `reports/research-replay.json:427`, `reports/research-replay.json:490`). Worker totals 76.69999998807907 ms with regret 41.400000005960464 and 0/6 (`reports/research-replay.json:364`).

The revision note concludes that the new controls reinforce the existing conclusion: no learned-scheduler deployment is justified for this archived workload (`reports/revision.md:33`). The handoff says retrospective replay still favors inline, and that this is not a result about all learning; it is a reason not to deploy a learned scheduler for this measured population (`HANDOFF.md:78`). The applied research note says the original cost reports favored always inline, and the new controls also select inline when retrospectively fitted (`RESEARCH.md:69`).

Learned linear and dense policies are not re-scored inside `research-replay.json`. Their loss to the fixed inline policy, by overhead, is the archived study result above (`reports/node-study.json:2111`, `reports/browser-study.json:2111`).

### Fresh Node run preserved only in the handoff transcript

`reports/verification-handoff.txt` records a later `npm run serve` that wrote a local study file and left the archived report hashes unchanged (`reports/verification-handoff.txt:22`, `reports/verification-handoff.txt:34`). That fresh summary, which is not the archived file, shows phase `complete`, parity true, duration 1730.404851 ms, profile load 0.16, 0.09, 0.03 (`reports/verification-handoff.txt:110`). Metrics: inline 37.646925999999894 ms, regret 0, 6/6 (`reports/verification-handoff.txt:118`); worker 103.71925599999992 ms, regret 66.07233000000002, 0/6 (`reports/verification-handoff.txt:126`); linear 38.6759099999997 ms, regret 1.0289839999998094, overhead the same, 6/6 (`reports/verification-handoff.txt:134`); dense 39.53046100000006 ms, regret 1.8835350000001654, 6/6 (`reports/verification-handoff.txt:142`). Terminal losses in that log: linear epoch 160, 0.035279835988776424; dense epoch 160, 0.023868537926693106 (`reports/verification-handoff.txt:107`). The structural check says version 1, four metrics, 15 rows, parity true, 50234 bytes (`reports/verification-handoff.txt:30`). Again the learned policies match inline's routes and add overhead.

### Synthetic Study

`reports/regression-study-report.json` records result `26c08cb6-2f12-4acc-8855-df209f6d173a`, purpose `mechanism`, one repetition (`reports/regression-study-report.json:3`, `reports/regression-study-report.json:12`). Scores: initial 2 achieved of 4, baseline 2 of 4, trained 4 of 4 (`reports/regression-study-report.json:16`). Operations: 3 executed trials, 9 completed goals, no capacity, infrastructure, deadline, interrupted, or content faults in the zeroed fault lists (`reports/regression-study-report.json:91`, `reports/refinement.md:9`). Uncertainty text: one repetition does not establish replicated capacity or quality (`reports/regression-study-report.json:14`). Recorded study duration in that JSON is 1845 with zero calls and zero tokens (`reports/regression-study-report.json:164`).

`STUDY.md` states the following from the retained native evidence in the tar archive, which was not opened here: initial loss 1.020438, largest development error 2.750727, largest confirmation error 3.093047, both populations fail; 220-epoch loss 0.007666, development 0.234574, confirmation 0.345481, both fail; 880-epoch loss 0.001506, development 0.099019, confirmation 0.144223, both pass (`STUDY.md:55`). Those three loss and error figures were not found in `reports/`. The note says the 220-epoch arm misses on 3 of 4 development inputs and 2 of 4 confirmation inputs, and the 880-epoch arm passes all 8 (`STUDY.md:61`). It says this does not establish scheduling improvement, and that the earlier cost reports still favor always-inline (`STUDY.md:63`). The applied note repeats that the longer fit does not establish scheduling utility, language understanding, cross-host transfer, or calibration (`RESEARCH.md:71`).

### Language-classifier probe, as the superseded note states it

24 of 59 exact held-out labels for the learned classifier; 27 of 59 for an independently authored lexical baseline; all examples synthetic (`reference/RESEARCH-before-revision.md:48`). The decision recorded there is to preserve the negative result and test a numerical application first (`reference/RESEARCH-before-revision.md:48`). The reference readme says the feasibility archive's language-task experiment recorded poor held-out generalization and recommended testing an execution-cost model first (`reference/README.md:3`). The probe is not a snapshot of the legacy inference repository (`reference/README.md:7`).

### Adverse fixture, not a device measurement

Helper tests use artificial costs inline = 4*n and worker = 200+n with four factors. At n=64 the training-fitted threshold chooses worker and incurs 8 units of route regret; the affine control selects inline (`reports/revision.md:37`). The Chromium helper JSON records that shape: threshold limit 128, lower inline, upper worker; prediction inline 256 versus worker 264 so choice inline; metric regret 8, with case-64 choosing worker at regret 8 and case-256 choosing worker at regret 0 (`reports/verification-browser-helpers.json:5`). The revision note says this proves a deficient rule can be exposed and does not establish a real execution crossover (`reports/revision.md:37`).

### Verification counts the documents attach to source generations

Original delivery record: Node 24.22.1, Linux x64, Chromium 156.0.8078.4, TypeScript 7.0.2, Vite 8.3.5, Vitest 5.1.0, Scaffold 0.0.122, Scaffold commit `1f73afbf3bdc93a54669af8e976eeb62ba52a11b` (`reports/verification.md:9`). Listed gates passed, including distribution 13 (`reports/verification.md:17`). It says the suites total 803 passing tests (`reports/verification.md:34`). The first aggregate run stopped on an abort-adapter mismatch; after repair, stages were run individually and the aggregate command was not repeated (`reports/verification.md:36`).

Study-refinement record: the same Node, Chromium, and Vitest versions; format, lint, check, build, and `npm test` exited 0; 31 files, 797 passing tests, 2 conditional skips; full default chain 44.331 seconds; `test:studies` 3.478 seconds (`reports/refinement.md:13`). Distribution was not rerun and is not inside the 797 (`reports/refinement.md:28`). A worker-guard mutation of `app/core/validators.ts` reports `mutatedExit` 1, `restoredExit` 0, `restored` true (`reports/verification-refinement.txt:426`). The mutated suite in that log is 2 failed and 3 passed, then 5 passed (`reports/verification-refinement.txt:411`).

Revision record, 2026-11-03: 21 passed, 0 failed, on Node 22.16.0; syntax diagnostics empty for 96 files with TypeScript 5.8.3; Chromium 144.0.7559.96 ran pure helpers only (`reports/revision.md:9`, `reports/verification-revision.json:2`). `reports/verification-decisions.txt` ends at 21 tests, 21 pass, 0 fail (`reports/verification-decisions.txt:132`). `reports/verification-mutation.txt` is a TAP log of 20 tests, 18 pass, 2 fail, with `0 !== 0.1` (`reports/verification-mutation.txt:160`, `reports/verification-mutation.txt:185`). The strings `mutatedExit` and `restoredExit` were not found in that file. The prose says removing selector overhead made the named proof fail, the source was restored byte-identically, and all 21 passed again (`reports/revision.md:10`). Full canonical gates were not run (`reports/revision.md:14`). Historical 797-test and Study results are not this revision's results (`reports/revision.md:43`, `HANDOFF.md:70`).

Handoff-pass checks in `reports/verification-handoff.txt`: format exit 0, lint exit 0, 5 guide tests passed, the retention probe passed with initial 2/4, baseline 2/4, trained 4/4, and the fresh Node run above (`reports/verification-handoff.txt:18`, `reports/verification-handoff.txt:28`). That pass says it changed documentation only relative to the then-current runtime (`reports/refinement.md:52`).

## 6. Open questions and stated constraints

The next question the superseded note names, and the handoff still points at, is whether a learned selector beats a cheap fixed or threshold rule on a declared population after full decision overhead (`reference/RESEARCH-before-revision.md:56`, `HANDOFF.md:76`).

Constraints the documents state for later claims:

- Do not call this source release-verified until the locked gates pass (`HANDOFF.md:5`, `START-HERE.txt:14`, `reports/revision.md:47`).
- Do not relabel previous successful gates as current (`CHANGELOG.md:19`, `reports/revision.md:43`).
- Do not claim calibrated probabilities, language understanding, live scheduling gains, or cross-host transfer without corresponding evidence (`HANDOFF.md:82`).
- Do not deploy a learned scheduler for the measured population on the strength of the retrospective replay (`HANDOFF.md:78`, `reports/revision.md:33`).
- A model that always picks inline can match the inline routes and still lose because prediction adds overhead; that supplies no case for a learned selector (`APPLICATION.md:118`).
- The recipe does not establish transfer to arbitrary `reason` definitions, agent tools, interpreters, different hardware, cold starts, contention, or mobile devices (`APPLICATION.md:120`).
- Three repetitions do not establish a stable latency distribution (`APPLICATION.md:120`).
- Exported predictions are point estimates, with no calibrated confidence or statistical interval (`APPLICATION.md:120`).
- Do not turn costs into softmax confidence (`RESEARCH.md:61`).
- Do not claim empirical monotonic risk as a theorem (`PLAN.md:31`, `RESEARCH.md:65`).
- Name the population and collection process behind any coverage claim (`RESEARCH.md:63`).
- Do not insert artificial delays into production measurements (`PLAN.md:13`).
- Do not manufacture a crossover to make learning look useful (`RESEARCH.md:73`).
- A package name alone is not a predictive feature (`APPLICATION.md:189`).
- A cost estimate is not evidence that two operations are interchangeable (`APPLICATION.md:187`).
- Teacher outputs are fallible labels, not truth (`RESEARCH.md:41`, `deep-research-report.md:44`).
- The failed lexical classifier is a warning that a narrow synthetic vocabulary did not establish semantic generalization (`RESEARCH.md:41`).
- Do not infer production utility from synthetic curve fitting (`PLAN.md:65`).
- Do not erase failed evidence (`PLAN.md:65`).
- Study fractions count criteria, not prediction-accuracy percentages or confidence (`STUDY.md:61`).
- Verification-run durations are not inference latency or cross-host performance (`reports/refinement.md:26`).
- The replay's zero overhead must not be compared with earlier model-overhead figures as a new complete-cost benchmark (`reports/revision.md:26`).
- The adverse fixture's numbers are test data, not measured milliseconds (`reports/revision.md:37`).
- Do not preload plausible benchmark numbers, hide a losing baseline, or animate a synthetic loss curve (`DESIGN.md:246`).
- Do not add a control until its value changes the study or prediction contract (`DESIGN.md:247`).
- No confidence chart before calibration exists (`DESIGN.md:54`).
- Source performance numbers from the papers are not measurements of this project (`research/sources.md:5`).
- Report-derived proposals that were not rerun, and for which no implementation or transferred performance claim is added: handwired numerical programs, SetFit-style encoder heads, distillation, selective classification, TinyML, MobileLLM, ONNX Runtime Web, Transformers.js, SafeTensors, GGUF, and WebGPU (`research/sources.md:20`).
- Exact API versions, browser support, and standards status must be rechecked when choosing a backend (`research/sources.md:22`).
- Original Deep Research citation tokens are not independently resolvable links (`research/sources.md:3`).
- Contextual bandits and online updates are not enabled (`RESEARCH.md:43`).
- The distribution suite's release mode treats an unreachable registry as a failure; the learner runs without a registry after installation (`APPLICATION.md:179`).
- Keep new output under the ignored temporary directory until it is deliberately retained with identity and collection notes (`HANDOFF.md:76`).
- A future warm-predictor number must not be silently relabeled onto the current totals (`MODEL.md:62`).

## 7. Duplication and staleness

"Stale" here means a status sentence that describes an earlier tree if read as the state after the 2026-11-03 research revision. No keep, move, or delete judgment follows.

| Path | What it holds | Overlap | Status claims stale relative to the 2026-11-03 revision | Content not found elsewhere in the scoped documents |
| --- | --- | --- | --- | --- |
| `deep-research-report.md` | Supplied research: decision-model recommendation, family rulings, proposed APIs, protocol, host rules, UX, roadmap (`deep-research-report.md:1`) | Same title and opening as `research/deep-research-report.md`; rendered, with citation tokens replaced, by `research/deep-research-report.html:3` | The file is a recommendation, not a status of the tree. Its sample APIs are marked illustrative (`research/sources.md:16`). Reading them as shipped would be wrong. | The proposal text itself. The applied notes summarize it and do not copy the type sketches or the roadmap. |
| `research/deep-research-report.md` | The copy the other notes link as the preserved report (`RESEARCH.md:7`) | Claimed byte-identical to the root file (`RESEARCH.md:7`, `reference/README.md:13`, `research/deep-research-report.html:3`). Compared byte for byte on 2026-11-03. | Same as the root file. | None established. Identity was not hashed. |
| `RESEARCH.md` | Applied interpretation: intent, status table, Jev, model selection, calibration, evidence ledger (`RESEARCH.md:1`) | Rendered inside `HANDBOOK.html:89`. Supersedes `reference/RESEARCH-before-revision.md` (`reference/README.md:13`). | The status table matches the changelog's implemented-versus-planned split (`RESEARCH.md:15`, `CHANGELOG.md:3`). Not stale as a revision status. | The status table and the ruling that Jev means TypeSafe's Jev (`RESEARCH.md:33`). |
| `MODEL.md` | Equations, parameter counts, controls, artifact versions, regret accounting (`MODEL.md:1`) | Rendered inside `HANDBOOK.html:217`. Application and design notes repeat the recipe and the regret definitions. | Describes the revision's mechanism and matches the changelog. Not stale. | The correction that arrays are ordinary JavaScript arrays (`MODEL.md:34`), the tie-break rule (`MODEL.md:40`), and the statement that p95 equals maximum on six rows (`MODEL.md:60`). |
| `PLAN.md` | Sequenced experiments and acceptance stops (`PLAN.md:1`) | Rendered inside `HANDBOOK.html:254`. The report's roadmap is the longer source of the same sequence (`deep-research-report.md:544`). | Written as the revision's plan, including "no tree is implemented in this revision" (`PLAN.md:25`). Not stale. | The seam table and the promotion rule (`PLAN.md:45`, `PLAN.md:65`). |
| `HANDOFF.md` | Revision status, read order, architecture map, pending gates, next experiment (`HANDOFF.md:1`) | Rendered inside `HANDBOOK.html:5`. `START-HERE.txt` compresses the same status. | Status matches `reports/revision.md`: focused checks passed, full gates not run (`HANDOFF.md:5`). Not stale. | The instruction that prior 797-test and Study results describe earlier source (`HANDOFF.md:70`). |
| `APPLICATION.md` | How to run and read the cost study, recipe, boundaries, extension notes (`APPLICATION.md:1`) | Recipe and regret rules also appear in `MODEL.md` and `DESIGN.md`. | Opens with the revision status and points at `reports/revision.md` (`APPLICATION.md:5`). The verify section still lists the full gate chain as the way to verify (`APPLICATION.md:145`). That chain is pending, and the top of the file says so. | The ownership table (`APPLICATION.md:126`) and the extension rules for agent and interpret (`APPLICATION.md:183`). |
| `STUDY.md` | The curve Study: settings, the loss table, how to retain a run (`STUDY.md:1`) | Criterion scores also appear in `reports/regression-study-report.json:16` and `reports/refinement.md:9`. | The banner says the harness and preserved evidence are unchanged and prior execution is historical (`STUDY.md:3`). That banner matches the revision note (`reports/revision.md:43`). | The loss and absolute-error table (`STUDY.md:55`), which is not in the readable Study JSON, and the retention-probe listing (`STUDY.md:94`). |
| `DESIGN.md` | Visual token mirror and UI map, plus a short revision note (`DESIGN.md:1`) | Policy-comparison behavior is also described in `APPLICATION.md` and `MODEL.md`. | The revision paragraph says full revised rendering remains a pending gate (`DESIGN.md:54`), which matches `reports/revision.md:14`. | The token tables and component ownership map (`DESIGN.md:142`). |
| `CHANGELOG.md` | 2026-11-03 revision: implemented, preserved, verification boundary, deferred (`CHANGELOG.md:1`) | Restates `HANDOFF.md` and `reports/revision.md`. | It is the revision record. Not stale. | The explicit preserved-byte and deferred-feature list in one place (`CHANGELOG.md:13`, `CHANGELOG.md:21`). |
| `START-HERE.txt` | Twenty-line entry note (`START-HERE.txt:1`) | Compresses `HANDOFF.md` and the revision boundary. | Says focused checks passed and the locked gate chain remains pending (`START-HERE.txt:14`). Matches the revision note. | The statement that the ZIP contains no `node_modules`, build output, caches, Git history, or temporary probes (`START-HERE.txt:18`). |
| `research/sources.md` | Six checked sources, proposals not reproduced, pointer to local evidence (`research/sources.md:1`) | Rendered inside `HANDBOOK.html:398`. | Current for the revision. | The S1–S6 table and the statement that citation tokens were not replaced with invented references (`research/sources.md:3`, `research/sources.md:7`). |
| `reference/README.md` | What the feasibility archive is said to contain (`reference/README.md:1`) | Points at `RESEARCH.md` and the superseded note. | Says the superseded note is superseded (`reference/README.md:13`). That sentence is current. | The archive's claimed contents: a local language-classifier probe, not the legacy inference repository, with a `README.txt` of method, negative results, and the cost-model recommendation (`reference/README.md:3`). |
| `reference/RESEARCH-before-revision.md` | The preceding interpretation (`reference/RESEARCH-before-revision.md:1`) | Shares user-intent themes with `RESEARCH.md` and is marked superseded (`reference/README.md:13`). | Stale if read as current. It says "jev" is unresolved (`reference/RESEARCH-before-revision.md:11`). `RESEARCH.md:33` later names TypeSafe's Jev. Its stage table is about the pre-revision measurements (`reference/RESEARCH-before-revision.md:44`). | The 24-of-59 and 27-of-59 language-probe counts (`reference/RESEARCH-before-revision.md:48`), and the pinned Handwired blob identity (`reference/RESEARCH-before-revision.md:26`). |
| `reports/refinement.md` | Verification of the Study refinement and the documentation handoff, before the research revision (`reports/refinement.md:1`) | Summarizes `reports/verification-refinement.txt` and `reports/verification-handoff.txt`. | Stale as a description of the current tree. It says the public learner and runtime dependencies match the preceding delivery and that a later pass changed documentation only (`reports/refinement.md:7`, `reports/refinement.md:52`). The revision changelog lists later application changes (`CHANGELOG.md:5`). Its 797-test result is explicitly not the revision's result (`reports/revision.md:43`). | The resolved rubric error and the `/proc/self/exe` probe note (`reports/refinement.md:40`). |
| `reports/revision.md` | What was and was not run on 2026-11-03, plus the replay table (`reports/revision.md:1`) | Rendered inside `HANDBOOK.html:320`. Numbers come from `reports/research-replay.json`. | This is the revision's own boundary statement. Not stale. | The rounded replay table and the adverse-fixture description (`reports/revision.md:28`, `reports/revision.md:37`). |
| `reports/verification.md` | Original delivery gates and the archived cost-study interpretation (`reports/verification.md:1`) | Rounds `reports/node-study.json` and `reports/browser-study.json`. Command text is in `reports/verification.txt`. | Stale if read as the revision. It points forward to the refinement record (`reports/verification.md:3`), and the revision note says those gates were not rerun (`reports/revision.md:14`). | The 803-test total, the 1733/1735 byte sentence, and the inspection notes (`reports/verification.md:34`, `reports/verification.md:59`, `reports/verification.md:63`). |
| `guides/learn.md` | Public regression API (`guides/learn.md:1`) | Names match the surface the changelog says was left unchanged (`CHANGELOG.md:6`). | The guide does not claim the revision's gates passed. Its "measured execution-cost study" pitch (`guides/learn.md:3`) does not mention threshold, formula, or regret. Those were added around the application (`CHANGELOG.md:5`). | The signature table and the two executable examples (`guides/learn.md:11`, `guides/learn.md:83`). |
| `guides/README.md` | Index of guides and directories (`guides/README.md:1`) | Points at `learn.md`, `APPLICATION.md`, `STUDY.md`, `DESIGN.md`, and the revision notes. | The research-handoff paragraph points at current files (`guides/README.md:5`). Not a stale status claim. | The directory responsibility table (`guides/README.md:21`). |
| `HANDBOOK.html` | Phone-oriented rendering of the handoff, applied research, model, plan, revision note, and sources (`HANDBOOK.html:3`) | Body follows those six Markdown files, labeled with `Source:` lines (`HANDBOOK.html:89`). | The working-scope box repeats the pending-gate status (`HANDBOOK.html:3`). Not stale. | The cover line "Small decisions. Explicit evidence.", the "5 numerical features → 8 tanh units → 1 cost estimate" graphic, the "57 trainable parameters" note, the six-chapter nav, and the footer (`HANDBOOK.html:3`, `HANDBOOK.html:447`). `delivery-audit.json` records 27 pages, 6 chapters, viewport 390, browser 144.0.7559.96 (`delivery-audit.json:81`). |
| `research/deep-research-report.html` | Readable rendering of the supplied report (`research/deep-research-report.html:3`) | Same section headings as the Markdown (`research/deep-research-report.html:4`). | The header says claims and illustrative APIs must be read with the applied decisions (`research/deep-research-report.html:3`). | The header disclaimer, the nav, and replacement of citation tokens by `[Original research citation]` (`research/deep-research-report.html:3`, `research/deep-research-report.html:5`). |
| `MANIFEST.json` | Schema `orkestrel-research-handoff` version 1, dated 2026-11-03, input ZIP and research hashes, then per-file byte counts and SHA-256 (`MANIFEST.json:2`) | `delivery-audit.json` records the same input hashes (`delivery-audit.json:3`). | It is an identity list for the handoff, and it says the manifest excludes itself (`MANIFEST.json:11`). It is not a prose status of the gates. | The per-file hashes. The file ends at `vite.config.ts` (`MANIFEST.json:988`). |
| `delivery-audit.json` | Packaging audit dated 2026-11-03 (`delivery-audit.json:2`) | Input hashes match `MANIFEST.json:5`. Changed-file list overlaps the revision changelog's areas. | The scope sentence matches the revision boundary (`delivery-audit.json:88`). | The changed-file list, empty deleted list, nested-archive file counts and hashes, handbook page count, and `authoredDocumentLinks.issues` empty (`delivery-audit.json:10`, `delivery-audit.json:35`, `delivery-audit.json:81`). |
| `reports/revision.patch` | Unified diff of the revision's application and tests (`reports/revision.patch:1`) | The changelog describes the same change in prose (`CHANGELOG.md:5`). | A diff has no status claim. The files it touches are the ones the audit lists as changed, plus two new test files. | The diff itself: `CostApplication.ts`, `constants.ts`, `index.html`, `CostStudy.ts`, `app/core/constants.ts`, `helpers.ts`, `types.ts`, four test files, and new `tests/setupDecisions.ts` and `tests/setupDecisions.test.ts` (`reports/revision.patch:1`, `reports/revision.patch:793`). |
| `reports/verification.txt` | Command-output log for the original delivery (`reports/verification.txt:1`) | Summarized by `reports/verification.md`. | Historical. The header says final suite results are summarized in `verification.md` (`reports/verification.txt:1`). | The raw logs, including the abort-adapter failure the summary mentions. |
| `reports/verification-refinement.txt` | Receipts for the refinement gates (`reports/verification-refinement.txt:1`) | Summarized by `reports/refinement.md`. | Historical relative to the revision. The header says final independent gates exited 0 (`reports/verification-refinement.txt:3`). | The `mutatedExit` JSON for `app/core/validators.ts` (`reports/verification-refinement.txt:426`) and the per-suite counts. |
| `reports/verification-mutation.txt` | TAP from a mutated decision-helper run (`reports/verification-mutation.txt:1`) | The revision note points here for the overhead negative control (`reports/revision.md:10`). | No status of the current tree. The log itself is a failure: 18 pass, 2 fail (`reports/verification-mutation.txt:185`). | The `0 !== 0.1` assertion (`reports/verification-mutation.txt:163`). |
| `reports/verification-install.txt` | The failed install (`reports/verification-install.txt:1`) | Cited by `reports/revision.md:13`. | The failure is the revision's recorded environment limit, not a claim that gates passed. | The `EBADDEVENGINES` text: npm 10.9.2 versus `>=11.6.0` (`reports/verification-install.txt:3`). |
| `reports/verification-handoff.txt` | Handoff-pass receipts and a fresh Node study log (`reports/verification-handoff.txt:1`) | Summarized in `reports/refinement.md:50`. The fresh metrics are not the archived `node-study.json`. | The pass predates the research-revision code changes. Hashes of the archived studies are recorded as unchanged (`reports/verification-handoff.txt:34`). | The fresh-run metrics (`reports/verification-handoff.txt:116`) and the prior-entry comparison (`reports/verification-handoff.txt:164`). |
| `reports/verification-decisions.txt` | TAP, 21 pass, 0 fail (`reports/verification-decisions.txt:132`) | Cited by `reports/revision.md:9`. | A revision check, not a full-gate claim. | The retrospective-replay subtest name (`reports/verification-decisions.txt:126`). |
| `reports/verification-revision.json` | Machine summary of the revision checks (`reports/verification-revision.json:1`) | Repeats counts from `reports/revision.md`. | The scope string says this is not the locked Scaffold gates (`reports/verification-revision.json:18`). | The compiler version 5.8.3 and the mutation expectation string "decision overhead is charged exactly once" (`reports/verification-revision.json:4`, `reports/verification-revision.json:16`). |
| `reports/verification-browser-helpers.json` | Chromium 144 pure-helper result (`reports/verification-browser-helpers.json:1`) | The adverse case is described in `reports/revision.md:37`. | The scope string excludes the application, HTTP, workers, and the trained neural model (`reports/verification-browser-helpers.json:2`). | The numeric helper result (`reports/verification-browser-helpers.json:4`). |
| `reports/browser-study.json` | Archived browser paired-replay report, version 1 (`reports/browser-study.json:2`) | Rounded in `reports/verification.md:49` and reused by `reports/research-replay.json:282`. | Historical version-1 evidence. The revision says existing reports remain version 1 (`APPLICATION.md:110`). | The raw rows, losses, and artifacts. |
| `reports/node-study.json` | Archived Node paired-replay report, version 1 (`reports/node-study.json:2`) | Rounded in `reports/verification.md:49` and reused by `reports/research-replay.json:9`. | Same as the browser file. | The raw rows, losses, and artifacts. SHA-256 recorded in the replay and the handoff log: `e98824b378337333f90088990c20c394c85fe4b64ecf11f385fd76bcdc0afa35` (`reports/research-replay.json:10`, `reports/verification-handoff.txt:10`). |
| `reports/regression-study-report.json` | Native Study scores for the curve comparison (`reports/regression-study-report.json:1`) | Scores are repeated in `STUDY.md:61` and `reports/refinement.md:9`. | Historical mechanism evidence. The Study guide says it was not rerun for the revision (`STUDY.md:3`). | The seal, identity hashes, and zeroed operation counts (`reports/regression-study-report.json:4`). |
| `reports/research-replay.json` | Retrospective threshold and formula replay (`reports/research-replay.json:1`) | Summarized in `reports/revision.md:22` and `RESEARCH.md:69`. | Dated with the revision and labeled as not fresh (`reports/research-replay.json:6`). | Per-row selections and the fitted coefficients (`reports/research-replay.json:12`). |

## 8. Unknowns

- `HANDBOOK.pdf` is in the tree and is named by `START-HERE.txt:3` and `HANDOFF.md:11`. It was not read. It is a binary. `delivery-audit.json:81` records a handbook of 27 pages and 6 chapters; that audit does not say those figures were measured from the PDF rather than the HTML.
- `reports/regression-study-evidence.tar.gz` was not extracted. Documents say it holds the native manifest, attempts, JSONL observations, seal, rubric, and assessment for result `26c08cb6-2f12-4acc-8855-df209f6d173a`, without runtime dependencies (`STUDY.md:86`). The audit says 10 files and SHA-256 `d6a6c2a98b19555ff62337ee52b2e696f048c08453ed20fa3dbbd1070cc959ad` (`delivery-audit.json:36`). The loss and absolute-error figures in `STUDY.md:55` were not found in any scoped file outside that guide, so they were not checked against the archive.
- `reference/orkestrel-feasibility-study-original.tar.gz` was not extracted. Documents say it holds the earlier language-classifier probe and a `README.txt`, and that it is not the legacy inference repository (`reference/README.md:3`). The audit says 12 files and SHA-256 `29bcc3978d90937d8b3e6d7305f37691a05f94e0d5adc0a2b04ba0e99c1224f7` (`delivery-audit.json:41`). The 24-of-59 and 27-of-59 counts were not checked against that archive (`reference/RESEARCH-before-revision.md:48`).
- `reports/verification-mutation.txt` does not contain the restored-run summary that `reports/revision.md:10` describes. Only the failing TAP, 18 pass and 2 fail, is in that file (`reports/verification-mutation.txt:185`).
- Source under `src/`, `app/`, and `tests/` was out of scope, so "implemented" above is the documents' claim. `README.md` is not in the brief's read list and was not read. `guides/scaffold.md` and `guides/guide.md` were off-limits and were not read.
- Whether `MANIFEST.json` lists every file now in the work tree was not re-enumerated. The brief said the tree was already mapped.
