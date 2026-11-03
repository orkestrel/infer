# Aligned implementation and research plan

Moved unchanged from commit `87a6463`. Its status sentences and links describe that commit; `plan.md` § State holds the state.

The target is a small portable decision-learning capability that improves an Orkestrel operation. The deliverable is a research revision, not a released scheduler. Every stage can stop with a simpler policy.

## Restore the locked gates

Use Node >=22.18 and npm >=11.6, restore the unchanged lockfile, and read the installed Scaffold authority. Run [HANDOFF.md's checks](HANDOFF.md#verify-the-revision). Resolve formatting, lint, type, browser, Study and distribution findings before declaring release readiness. The present environment ran direct-source checks but could not restore the declared toolchain. No dependency constraint was weakened.

Acceptance: the declared gates pass on revised source; browser and Node reports include all controls and version-2 metadata. Record exact commands, versions and results separately from historical evidence.

## Establish a useful decision population

Keep reason as the deterministic correctness oracle and the existing worker capability as execution machinery. Choose a real workload where parallel computation could repay transfer and queue costs. Vary subjects, definition complexity and actual resource conditions within declared bounds. Do not insert artificial delays into production measurements.

Collect complete paired costs, preserve raw observations and parity, counterbalance or preregister randomized route order, and collect independent sessions. Split related rows by workload family and session before fitting. Keep repeated measurements together. The current size-group holdout does not prove host/session transfer.

Compare fixed routes, fitted threshold, affine formula, linear regression and dense model. Fit controls on training data only. Freeze hyperparameters and a minimum useful improvement before confirmation. Define thresholds from development data, not the final outcome.

Acceptance: real routes trade places; a claimed advantage survives independent evaluation with selector overhead and correctness checks. Report session-level paired differences and uncertainty. If a fixed route or simple control matches within noise, keep it and stop expanding placement learning.

## Compare compact trees

After the decision population is informative, add a bounded tree arm with explicit depth, node count, leaf behavior and artifact limits. Reuse contract at imported boundaries. Train and evaluate in TypeScript. Compare training cost, artifact bytes, cold loading, warm prediction and decision regret.

Acceptance: the tree earns its implementation surface against existing controls on the frozen protocol. A tree win is a successful outcome; this is not a neural-only project. No tree is implemented in this revision.

## Add calibrated deferral

Create separate training, development, calibration and final-test populations. For costs, compare residual intervals or held-out decision-margin rules. Define refusal for unsupported task, feature range or host profile. Keep fallback in application policy.

Compare accepted risk, coverage and full cost with no-deferral baselines. Inspect subgroups and changed sessions. Conformal coverage depends on its assumptions, not static types. Do not claim empirical monotonic risk as a theorem.

Acceptance: untouched data shows useful, nontrivial coverage and acceptable risk. Rejected cases follow a declared deterministic policy. No softmax-on-cost confidence shortcut.

## Prove reuse with another task

Keep features and candidate meaning outside the numerical core. Select one consumer with available labels and downstream value: already-retrieved repository evidence, supported recipes or already-authorized actions. Do not implement all adapters speculatively.

For evidence ranking, preserve retrieval order as a baseline. Use reviewed relevance labels and hold out repositories or task families, not neighboring snippets. Start with fixed lexical/structural features. Introduce pairwise/listwise training only for a measured deficiency. Charge retrieval and feature cost.

Acceptance: the mechanism serves genuinely different task semantics, with useful held-out outcomes. Then introduce the smallest task/candidate contract in types.ts and check fleet naming. No predeclared universal predictor interface without its consumer.

## Connect the correct ecosystem seam

| Capability | Decision |
| --- | --- |
| agent tool | Put a cost predictor inside a validated deterministic tool handler |
| agent JudgeInterface | Support only genuinely trained question semantics; refuse other questions |
| reason | Keep exact evaluation; learning may estimate cost or rank eligible definitions |
| interpret | Preserve synchronous extraction; async encoding is a separate stage |
| contract | Reuse exact guards, shapes and ownership at untrusted boundaries |
| study | Execute real arms, seal evidence, grade separately; preserve failed/unknown results |
| worker | Reuse resources rather than building another pool |

A judge identity must bind task, features, labels, weights, calibration and refusal policy. A protocol string is not enough for answer-cache identity. This semantic envelope is not already implemented.

## Language and generative expansion

Revisit language with representative data that addresses the historical classifier's vocabulary and compositional failures. Compare deterministic parsing and reviewed lexical baselines first. A frozen encoder plus small head or teacher-distilled classifier is a candidate when cheap features plateau. Preserve teacher identity, prompt revision, review and disagreements. Include encoder/tokenizer/index size and latency.

Generation enters only when necessary outputs cannot be represented as bounded decisions plus code. Keep it at the agent provider seam. ONNX, Transformers.js, WASM and native runtimes are interoperability candidates, not dependencies added here. GPU support requires a whole-batch advantage including initialization and data transfers.

## Handoff rule

Promote a capability with authoritative types, a real consumer, negative controls, independent evaluation, artifact semantics and exact checks. Keep unsupported proposals in this plan. Do not erase failed evidence or infer production utility from synthetic curve fitting.
