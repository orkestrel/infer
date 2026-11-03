# Study refinement verification

The refinement passes the full default test chain and the separate on-demand Study comparison. The recorded curve comparison retains the baseline's accuracy failure and accepts the fixed longer fit. The worker protocol repair rejects the sparse and inherited-envelope inputs that the earlier guard accepted.

## Scope and result

The package remains one unpublished `@orkestrel/learn` project. Study 0.0.9 is a development dependency. The public learner source, exported package surface, browser interface, styles, and runtime dependency declarations match the preceding delivery. Scaffold's repair command generated the dedicated studies project and script.

The [learning comparison guide](../STUDY.md) records the fixture, development/confirmation split, refinement decision, numerical results, and interpretation limits. The [native report](regression-study-report.json) and [native evidence archive](regression-study-evidence.tar.gz) preserve the completed comparison. The report has 3 executed trials, 9 completed goals, 12 criterion judgments, and no operational failures. Both accuracy criteria fail for the initial and baseline arms; all criteria pass for the 880-epoch arm.

## Independent execution gates

The following commands completed sequentially with exit code 0. The [command receipts](verification-refinement.txt) retain their full output and elapsed times. The run used Node 24.22.1, Linux x64, Chromium 156.0.8078.4, Vitest 5.1.0, and the locked dependency installation.

| Command                | Result                                                                                   |
| ---------------------- | ---------------------------------------------------------------------------------------- |
| `npm run format:check` | Passed                                                                                   |
| `npm run lint:check`   | Passed with warnings denied                                                              |
| `npm run check`        | Passed root, source core/styles, and application core/browser/server                     |
| `npm run build`        | Passed library, declarations, styles, browser application, Node command, and Node worker |
| `npm run test:studies` | 1 file, 1 passing comparison; separate from every ordinary gate                          |
| `npm test`             | 31 files, 797 passing tests, 2 conditional skips; complete aggregate exit 0              |

The default-chain passing counts are 24 source-core, 1 style, 31 application, 2 journey, 179 policy, 544 configuration, 10 setup, 1 browser-setup, and 5 guide tests. The setup total includes the four grader controls. The policy skip applies to a rule table authored locally only in Scaffold. The configuration skip covers an unavailable declaration extractor; the extractor resolves here and its working branch runs. No learner, application, worker, journey, or Study test is skipped.

The full default chain completed in 44.331 seconds; the separate Study command completed in 3.478 seconds, including runner startup. These are verification-run durations on this host. They are not inference latency or cross-host performance claims. Each stage's before/after repository status matched; the verifier made no authored-file changes.

The distribution suite's 13 passing tests belong to the [original delivery record](verification.md). That suite was not rerun for this refinement because the published learner source, exports, and runtime dependencies are unchanged. Its earlier result is not included in the 797-test count.

## Regression proof and review

The guard mutation restored the exact earlier implementation while retaining the added tests. The mutated run collected 5 tests and failed the sparse-array and inherited-envelope assertions; the other 3 passed. After restoring and checking the refined file's SHA-256 digest, all 5 passed. The mutation tool reported `mutatedExit: 1`, `restoredExit: 0`, and `restored: true`; see the command receipts.

Eight focused tests were added: 3 worker-guard cases, 4 grader cases, and 1 full Study comparison. The grader cases distinguish wrong predictions, missing evidence, broken serialized restoration, and incomplete observations. The full comparison uses the actual learner and native Study result/assessment stores.

An independent source review confirmed the declared learner execution, separated grading, negative controls, digest scope, legitimate worker callers, and on-demand configuration. It found no qualifying regression or dropped requirement. Its source claims were accepted before the independent execution gates.

## Resolved setup issues

The first native assessment returned `StudyError: Rubric omits a declared goal`. The complete-evidence criterion was attached to `fit`, preserving its full-horizon checks, so every declared goal has criterion coverage. The corrected comparison and retained assessment passed.

A temporary retention probe encountered an occupied destination. A fresh conventional Study output directory resolved that probe failure, and the native files were preserved in the evidence archive. The passing on-demand suite owns and removes its own scratch directory. Temporary probes and failed retention output are excluded from the delivery.

An early restricted compiler probe could not resolve `/proc/self/exe`. The independent compiler, build, and browser gates used the execution environment required by this host and passed. No source workaround or package permission change was introduced.

## Handoff readiness

The final handoff pass adds an explicit intent and research brief, a fresh-session continuation brief, archive bootstrap instructions, and an executable Study retention procedure. The application and handoff guides now share the same next experiment. The Node quick start writes to `tmp/studies/node-study.json` so a fresh run preserves delivered evidence. The research brief identifies pinned sources and distinguishes user goals, source observations, design judgments, measured results, and unimplemented ideas.

An independent reader confirmed that all four identified documentation gaps were closed. An independent verifier passed the scoped formatter, retention-probe lint, all five guide tests, the exact documented retention probe, and the documented Node run. The retained probe completed three trials and nine goals; the Node result contained 15 parity-checked rows and both trained artifacts. The [handoff command receipts](verification-handoff.txt) preserve the commands, output, and report identity checks.

The preserved Node and browser report hashes are unchanged. This pass changes documentation only; runtime source, persistent tests, configuration, dependencies, and the lockfile remain unchanged. The earlier full verification remains the runtime record, rather than a claim that the full suite ran again during this handoff pass. Temporary probes and fresh measurements remain outside the source ZIP.
