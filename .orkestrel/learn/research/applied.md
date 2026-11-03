# Research applied to the decision-model project

Moved unchanged from commit `87a6463`. Its status sentences and links describe that commit; `plan.md` § State holds the state.

This revision keeps one portable numerical package and strengthens the application that tests it. The question is whether a cheap learned decision improves a real Orkestrel operation after paying for features, loading, prediction and selection. Lower training loss alone does not answer that question.

The supplied [Deep Research report](research/deep-research-report.md) is preserved byte for byte. This document is the implementation-oriented interpretation. [Sources](research/sources.md) distinguishes primary-source checks from report-only proposals. [The previous research note](reference/RESEARCH-before-revision.md) remains historical context.

## User intent

Build small, focused, fast models through a complete JavaScript/TypeScript lifecycle: data preparation, training, testing, artifact export, loading and use. Keep the numerical mechanism host-independent. Use browser and server capabilities through explicit seams when measurements justify them. Orkestrel is the ecosystem; the earlier inference repository is not a dependency or architectural requirement.

Type strictness makes inputs, outputs, supported tasks and failure states explicit. It does not make a learned answer correct, a probability calibrated, or an action authorized. Deterministic application code keeps those responsibilities.

## Research decisions and current status

| Direction | Applied decision | Status |
| --- | --- | --- |
| Bounded decisions before general generation | Preserve scalar regression; keep route selection in the application | Implemented; not a language judge |
| Credible simple alternatives | Add training-only threshold and affine cost controls | Implemented and directly tested |
| Downstream decision quality | Export per-case choices and regret; display regret and overhead | Implemented; full revised app gate pending |
| Independent evaluation | Preserve size-group holdout; specify session and calibration splits | Expanded protocol planned |
| Trees before a larger neural runtime | Compare bounded trees after realistic crossover data exists | Planned; no tree code shipped |
| Reusable candidate scoring | Design the smallest task adapter with a real second consumer | Planned; no universal API shipped |
| Actionable uncertainty | Require separate calibration, coverage/risk evidence and fallback | Planned; no confidence invented |
| Portable execution | Leave the public core and dependency declarations unchanged | New pure helpers checked in Node and Chromium |
| Reproducibility | Preserve raw research, historical reports, Study evidence and lockfile | Implemented |

## What Jev contributes

TypeSafe's official introduction describes state plus typed questions and probabilistic answers. The relevant product shape is choosing among supplied alternatives, answering a yes/no question, or returning a score while ordinary software controls action. The current prototype is not equivalent: it estimates elapsed milliseconds from numerical features, cannot understand arbitrary questions, and has no calibrated semantic probabilities.

A later local adapter may implement the agent judge contract only for a declared supported task. Structural compatibility with a choice question is insufficient. Task semantics, features, weights, candidate labels, calibration and refusal behavior all affect model identity. A cost model belongs inside a deterministic tool handler unless a separate probability-learning task has actually been trained.

The preceding handoff left “Jev” unresolved. In the supplied report and this revision it refers to TypeSafe's Jev, checked against the official introduction. Vendor interface descriptions are not evidence of a tiny locally reproducible architecture. See source S1.

## Model selection and data

Linear regression and a small tanh MLP remain economical numerical baselines. Tabular research supports comparing bounded trees rather than assuming a neural model is best. TabM concerns its own parameter-efficient ensemble design; this project's plain eight-unit MLP does not inherit those results. Sources S2 and S3 motivate a comparison, not a predetermined winner.

The new threshold minimizes training route cost over fixed routes and boundaries of subjects times factors. The affine control fits a separate least-squares line for each route. They ask whether the useful relationship is simpler than a neural predictor. Neither removes the need for independent-session testing.

For text, the failed historical lexical classifier remains a warning: fitting a narrow synthetic vocabulary did not establish semantic generalization. Reviewed labels, frozen pretrained representations or distillation may help later. Charge tokenization, encoder download, representation generation and retained memory to the whole system. Teacher outputs are fallible labels, not truth.

Retrieval can supply evidence candidates and features without becoming a generative chatbot. Pairwise/listwise learning becomes relevant if measured candidate interactions require it. Start with a fixed candidate feature schema and compare against the original retrieval order. Contextual-bandit or online updates require explicit exploration cost, logged propensities and counterfactual evaluation. None is enabled here.

## Lessons from other runtimes

| Pattern | Translation | Boundary |
| --- | --- | --- |
| Learned compiler costs | Evaluate the choice made from a prediction | Total cost and regret, not only prediction error; S4 |
| Python training pipelines | Version features, splits, training settings and artifacts | Actual fitting stays TypeScript |
| C++/Rust/TinyML deployment | Bound dimensions, memory and artifact sizes | No native/WASM backend without a measured need |
| Data-only tensor formats | Serialize data, not executable deserialization | JSON is adequate for these tiny artifacts |
| Worker systems | Reuse pools and measure communication | Responsiveness does not imply speedup |
| GPU numerical programs | Amortize setup over compatible batches | No GPU backend in this revision |
| Structured LLM outputs | Close and validate allowed outputs | Valid syntax is not calibrated accuracy |

These are engineering translations of the report, not new benchmarks of those runtimes. Browser compatibility, numerical equivalence, cold loading, memory and device performance each need their own evidence.

## Calibration and refusal

There is no calibration split or uncertainty estimator in the current study. Do not turn negative predicted costs into softmax “confidence”: rescaling costs changes that distribution without establishing correctness probabilities.

A later cost model may use residual calibration or prediction intervals, with an application rule that defers when predicted advantage is small relative to observed uncertainty. Conformal methods require their stated assumptions; changed hosts and timing sessions may violate exchangeability. Name the population and collection process behind any coverage claim. See S5.

For classification/ranking, measure probability quality and risk versus coverage on untouched data. Raising a threshold need not improve empirical risk monotonically. Report failures and subgroups rather than asserting a monotonic guarantee.

## Evidence ledger

The original cost reports favored always inline across all held-out workloads. The new controls also select inline when retrospectively fitted to the archived training rows. That replay sets selector overhead to zero only to isolate route choice. It is not a fresh benchmark and supports no new speed claim.

The preserved synthetic Study shows a longer fit passing its bounded curve criterion. It does not establish scheduling utility, language understanding, cross-host transfer or calibration. No prior evidence was overwritten.

This revision adds stronger controls and clearer semantics. It does not manufacture a crossover to make learning look useful. [PLAN.md](PLAN.md) defines experiments and stop conditions; [reports/revision.md](reports/revision.md) records the checks actually run.
