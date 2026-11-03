# Research revision verification — 2026-11-03

This is a source handoff with focused checks, not a release-certified build. The public numerical core and dependency lock are unchanged. New application controls, metrics, UI and tests still require the complete locked Scaffold gate chain on a compatible installed toolchain.

## Checks actually performed

| Check | Result and boundary |
| --- | --- |
| Native direct-source behavior | 21 passed, 0 failed, 0 skipped on Node 22.16.0: 20 baseline/metric cases and one retrospective replay |
| Negative control | Removing selector overhead from regret caused the named overhead proof to fail; source restored byte-identically; all 21 passed again |
| Syntax transpilation | 96 TypeScript files transpiled with TypeScript 5.8.3 and no syntax diagnostics; not a semantic typecheck |
| Real Chromium helper check | Chromium 144.0.7559.96 executed the actual transpiled pure helpers as in-memory ES modules and matched the declared rule, formula, prediction and regret |
| Locked dependency installation | Attempted; blocked by npm devEngines and older Node/npm; registry DNS also unavailable for a separate toolchain install |
| Full canonical gates | Not run: locked formatter/linter, semantic typecheck, build, Vitest/Study, complete browser journeys and package distribution |

The Chromium check did not execute the full application, train the neural model, serve HTTP, run workers or prove device performance. Local HTTP navigation was blocked by this environment's browser policy, so the pure-helper check used in-memory modules instead. No browser or package behavior was replaced by a fake.

The native resolver only mapped relative .js source specifiers to their existing .ts files. It supplied no fake dependency or replacement implementation. The exercised helper module has no external runtime dependency. Equivalent behavioral assertions are promoted into tests/app/core/helpers.test.ts. The temporary probes are excluded from delivery, as Scaffold requires.

Raw records: [native proofs](verification-decisions.txt), [mutation](verification-mutation.txt), [browser helper result](verification-browser-helpers.json), [syntax and scope](verification-revision.json), [install failure](verification-install.txt). Tool versions differ from the declared release toolchain; do not equate these checks with that toolchain's gates.

## Retrospective application of the new controls

[research-replay.json](research-replay.json) records original source hashes, fitted controls, individual selected routes and metric summaries. The archived paired timings were reconstructed without changing their medians. Only archived training rows were used for fitting; held-out outcomes were used for evaluation.

These data were already inspected in previous development. This is not fresh confirmation, a live scheduler trial or a new hardware benchmark. Selector overhead is deliberately set to zero only to compare route choices. Do not compare these figures with previously reported model overhead as if they were a new complete-cost benchmark.

| Archived population | Inline route total | Worker route total | Threshold/formula route total | Threshold/formula route regret |
| --- | --- | --- | --- | --- |
| Node, six held-out workloads | 36.009316 ms | 110.503735 ms | 36.009316 ms | 0 ms |
| Browser, six held-out workloads | 35.300000 ms | 76.700000 ms | 35.300000 ms | 0 ms |

The fitted threshold reduces to fixed-inline in both archives. The affine control chooses inline for every held-out row. The new controls therefore reinforce the existing conclusion: no learned-scheduler deployment is justified for this archived workload.

## Deliberate adverse fixture

The helper tests use artificial costs inline = 4*n and worker = 200+n, with four factors. At n=64, the training-fitted threshold chooses worker and incurs 8 units of route regret; the affine control selects inline. The mistake is retained and asserted. These numbers are test data, not measured milliseconds from a device. This fixture proves the comparison can expose a deficient decision rule; it does not establish a real execution crossover.

## Source and evidence preservation

The manifest, lockfile and every public src/core file are unchanged. All pre-existing files under reports/ and both original evidence archives remain byte-identical to the supplied ZIP. New reports use distinct filenames. The full uploaded research Markdown is also byte-identical. MANIFEST.json and delivery-audit.json record the final identities and packaging checks.

Historical 797-test and separate Study results remain in the original records. They describe the previous source and were not rerun or recounted as this revision's results. No independent second reviewer is claimed for this revision.

## Required next verification

Restore declared Node/npm versions and run the command chain in [HANDOFF.md](../HANDOFF.md#verify-the-revision). Apply canonical formatting as needed; fix actual lint/type/build findings rather than suppressing them. Run the revised browser comparison and export a version-2 result on a real machine. Only then promote the source as fully gate-verified. New independent-session data is required before any policy-performance claim.
