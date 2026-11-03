# Research revision — 2026-11-03

## Implemented

- Added fixed-or-threshold selection and separate affine route-cost controls in app/core/helpers.ts, with contracts in app/core/types.ts.
- Expanded comparisons without changing public scalar regression or adding dependencies.
- Recorded per-case decisions and regret summaries; separated route regret and decision overhead.
- Updated completed application exports to version 2. Scalar artifacts remain version 1.
- Updated browser labels/bars, model explanation and associated test expectations.
- Added mirrored proofs for fitting boundaries, held-out leakage, bounds, numerical limits, overhead accounting and evidence ownership.
- Preserved raw research and added applied decisions, actual-model documentation, a gated plan and continuation instructions.

## Preserved

The manifest, lockfile, all public core source, historical cost reports and regression Study evidence remain byte-identical to the supplied ZIP. The prior research note is retained in reference/RESEARCH-before-revision.md. The original feasibility archive remains historical.

## Verification boundary

Native direct-source checks and a real Chromium pure-helper check passed. Locked Scaffold gates were unavailable because Node/npm were below the required versions and the registry could not be resolved. Previous successful gates are not relabeled as current. See reports/revision.md.

## Deferred

Calibration, generic candidate APIs, semantic artifact identity, a local judge, live scheduler trials, trees, pretrained encoders, generation and GPU support are planned experiments, not working features here.
