# Handoff: research-aligned revision

Start with [AGENTS.md](AGENTS.md). Use Node >=22.18 and npm >=11.6 to restore the unchanged lockfile. Read the installed Scaffold authority and matching rules before editing.

**Status:** research and plan are integrated; baseline/regret code is revised; focused direct-source checks passed. The complete locked build, type, lint, browser, Study and distribution gates were not rerun here. Do not call this source release-verified until those gates pass. See [current verification](reports/revision.md).

## Read in this order

[RESEARCH.md](RESEARCH.md) explains intent and applied research. [MODEL.md](MODEL.md) explains the actual numerical mechanism. [PLAN.md](PLAN.md) separates implemented work from later experiments. [APPLICATION.md](APPLICATION.md) explains measurements and visual controls. [STUDY.md](STUDY.md) explains the independent numerical Study. [guides/learn.md](guides/learn.md) remains the public API guide. The unmodified research is [research/deep-research-report.md](research/deep-research-report.md).

The phone-readable [HANDBOOK.pdf](HANDBOOK.pdf) and [HANDBOOK.html](HANDBOOK.html) cover this handoff, the model, applied research, plan and current verification. Detailed API/experiment guides and the full report remain separate files in the archive.

## What changed

The application compares fixed inline, fixed worker, a training-fitted threshold, a training-fitted affine formula, linear regression and the small MLP. It exports per-case selections and total/mean/median/p95/maximum regret, distinguishes route regret from decision overhead, and renders regret bars. The browser explains the feature/parameter layout.

Completed reports use version 2 and carry protocol text and fitted controls. Numerical Regression artifacts remain version 1. Public core, manifest, dependencies, lockfile, prior measurements and prior Study evidence are unchanged. No classifier, local judge, confidence estimator, tree, generator or GPU backend was added.

[CHANGELOG.md](CHANGELOG.md) maps changes. [MANIFEST.json](MANIFEST.json) records delivered file hashes and input identities. Its own hash is excluded to avoid circularity.

## Architecture map

| Area | Responsibility |
| --- | --- |
| src/core | Scalar fitting, prediction, numerical validation and frozen artifacts |
| app/core | Reason workloads, features, controls, paired measurement and replay |
| app/browser | Browser workers, controls, charts and export |
| app/server | Node command and existing worker adapter |
| tests/setupStudy.ts | Actual Orkestrel Study declaration, execution and independent grading |
| tests/studies/regression.test.ts | Explicit numerical Study comparison |
| tests/app/core/helpers.test.ts | Baseline, leakage, bounds, regret and ownership proofs |
| tests/setupDecisions.ts | Artificial paired fixture, not hardware performance evidence |
| reports | Historical records and clearly separated revision evidence |

The cost regressor is not a Jev-like semantic probability model. Bounded typed decision learning is the direction, but candidate semantics and calibration need real consumers and data.

## Run and inspect

After installation:

```sh
npm run dev
```

Select **Start study**. Measurements and model fits are local. The comparison now includes threshold and formula controls. Regret values expose descriptive mean, median, p95 and maximum in tooltips; JSON exports retain those values and individual choices. The prediction inspector still compares linear/dense point estimates with measured costs. It does not display fabricated confidence.

For a new Node session, preserve delivered evidence:

```sh
npm run build:app:server
npm run serve -- --output tmp/studies/node-study.json
```

## Verify the revision

Use declared versions and existing scripts. Do not weaken constraints or substitute dependency versions to make a gate green.

```sh
npm ci
node node_modules/playwright/cli.js install chromium
npm run format:check
npm run lint:check
npm run check
npm run build
npm test
npm run test:studies
npm run test:distribution
```

The compatible-browser override is documented in APPLICATION.md. The separate Study command is intentional. Prior 797-test and Study results describe earlier source, not this revision.

Canonical formatting may need normalization once the locked formatter is restored. Temporary native probes are excluded; their behavioral assertions were promoted into the mirrored Vitest helper suite, and execution/mutation transcripts are retained under reports/.

## Continue the experiment

Restore the gates first, then follow [PLAN.md](PLAN.md): collect a real route crossover across independent sessions, compare the new controls, and keep a simpler policy when it is equivalent or better. Only then compare trees, add calibrated deferral and prove another task. Keep new output under tmp/ until deliberately retained with identity and collection notes.

Retrospective replay still favors inline. That is not a result about all learning; it is a reason not to deploy a learned scheduler for this measured population.

## Instruction for the next session

Read AGENTS.md and restore the locked Scaffold toolchain. Read HANDOFF.md, RESEARCH.md, MODEL.md, PLAN.md and reports/revision.md. Treat the Deep Research report as source material, not code authority. Finish pending canonical checks before expanding this revision. Preserve historical measurements and retain the simplest policy that wins independent evaluation. Do not claim calibrated probabilities, language understanding, live scheduling gains or cross-host transfer without corresponding evidence.
