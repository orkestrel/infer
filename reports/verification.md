# Verification record

This document preserves the original delivery's checks and timing observations. See the [Study refinement verification](refinement.md) for the subsequent Study integration, guard correction, and completed aggregate test run.

The delivered source passed the listed checks, and both built applications completed a real measurement-and-training run. The recorded workload favors always running inline; the learned policies add selection overhead without changing that route choice.

## Environment and provenance

The run used Node 24.22.1 on Linux x64, Chromium 156.0.8078.4, TypeScript 7.0.2, Vite 8.3.5, Vitest 5.1.0, and Scaffold 0.0.122. The dependency lock records the complete installation. The Scaffold source used for generation was commit `1f73afbf3bdc93a54669af8e976eeb62ba52a11b`.

The automated journeys exercised 1280 × 800 and 390 × 844 viewports. Direct inspection of the built application used 1440 × 1000 and 390 × 844. The compact view is a desktop-browser viewport emulation, not a physical-phone performance test.

## Verification gates

The following commands passed. Counts include Scaffold's generated policy and configuration proofs, not only the learner's tests.

| Command                      | Result                                                                                                |
| ---------------------------- | ----------------------------------------------------------------------------------------------------- |
| `npm run format:check`       | Passed                                                                                                |
| `npm run lint:check`         | Passed with warnings denied                                                                           |
| `npm run check`              | Passed for root, source core/styles, and app core/browser/server                                      |
| `npm run build`              | Passed for core ESM/CommonJS declarations, styles, browser application, Node command, and Node worker |
| `npm run test:src:core`      | 24 passed                                                                                             |
| `npm run test:src:styles`    | 1 passed                                                                                              |
| `npm run test:app`           | 28 passed                                                                                             |
| `npm run test:journey`       | 2 passed                                                                                              |
| `npm run test:policy`        | 179 passed; 1 conditional case not applicable                                                         |
| `npm run test:config`        | 544 passed; 1 conditional case not applicable                                                         |
| `npm run test:setup`         | 6 passed                                                                                              |
| `npm run test:setup:browser` | 1 passed                                                                                              |
| `npm run test:guides`        | 5 passed, including a run before build output existed                                                 |
| `npm run test:distribution`  | 13 passed against an installed local package                                                          |

The test suites total 803 passing tests. The policy skip checks a writing table authored only in Scaffold itself. The configuration skip checks behavior when the declaration extractor is absent; the extractor is installed in this project. No learner, worker, application, journey, or distribution test was skipped.

The first aggregate test run stopped on an abort-adapter mismatch. After the repair, the affected suite and every remaining stage were run individually and passed. The aggregate command was not repeated. See [recorded command output](verification.txt) for the verification history.

The installed-package test loads ESM, CommonJS, and a physically copied ESM package. It checks distinct constructors, reciprocal error recognition, and restored predictions. Numerical tests compare every fitted derivative with finite differences and include an inverted-gradient control. Real-worker tests check complete ordered results, cancellation, disposal, frozen observations, and normalization fitted from training rows alone.

The canonical Scaffold audit reported no drift or questions. The fleet surface check reported no collisions, conflicts, or advisories against the installed catalog. The frontend static audit reported no findings. Source review checked the model math, training split, measurement scope, host boundaries, and lifecycle behavior before the execution gates.

## Recorded runs

The exact evidence is in [node-study.json](node-study.json) and [browser-study.json](browser-study.json). Each file contains 15 workload rows, 45 paired result comparisons, 322 loss observations, both artifacts, the host profile, and the complete replay metrics.

The following values are sums over six held-out workloads: each policy selects a recorded route median, and learned policies add measured selection overhead. They are not per-call latency or live scheduler benchmarks.

| Policy         | Node replay ms | Browser replay ms | Node fastest routes | Browser fastest routes |
| -------------- | -------------- | ----------------- | ------------------- | ---------------------- |
| Always inline  | 36.009         | 35.300            | 6/6                 | 6/6                    |
| Always workers | 110.504        | 76.700            | 0/6                 | 0/6                    |
| Linear model   | 37.004         | 36.300            | 6/6                 | 6/6                    |
| Small dense    | 37.718         | 36.700            | 6/6                 | 6/6                    |

Both learned policies chose inline for every held-out workload. Always-inline therefore had the same route choices with no selection overhead. The result supports using that fixed baseline for this recipe; it does not support deploying a learned scheduler yet.

The measured selection region includes artifact validation/copying, predictor construction, feature computation, both route predictions, and selection. A later warm-predictor experiment can measure a reused predictor separately, without silently comparing that number with these broader totals.

The complete Node study took 1.805 seconds, and the browser study took 3.757 seconds. Those durations include the experiment and training. The compact serialized dense artifacts contain 1733 bytes for Node and 1735 bytes for the browser, including coefficients and normalization. These are model-data sizes, not total JavaScript bundle sizes.

## Direct browser inspection

The built application completed measurement, both fits, and the policy comparison without a page error. The inspector refused subject count 9, accepted the held-out count 64, and displayed prediction and recorded timing separately. The downloaded JSON passed the expected complete-report shape checks. At a 390-pixel viewport, the document had no horizontal overflow. The charts, controls, table, and comparison remained usable in the inspected layouts.

The browser screenshots were used for inspection and are not part of this archive. Run the application to inspect fresh measurements on your own machine.

## Interpretation limits

These reports are single-session examples from one Linux host. The quantitative workload family, small fixed dataset, warm worker pool, and three repetitions do not establish general scheduling performance. The study has no live learned-policy trial, remote browser-to-server transport, calibrated confidence estimate, or agent harness integration. Safari, Firefox, Bun, Deno, and physical mobile hardware were not exercised.

See the [application guide](../APPLICATION.md) for the measurement definitions and the [handoff](../HANDOFF.md) for the next experiment.
