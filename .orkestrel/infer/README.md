# Campaign Index (`.orkestrel/infer/`)

Step 2 (`bb24b76`, tag `learn-step2-closed`, `VERDICT: PASS`), Step 3 (`f85c7438` / `train` `7f0bea4`, `VERDICT: PASS`), Step 4 (`485abdae` / `train` `5a2d038`, `VERDICT: PASS`), and **Step 5** (`infer@60bd63db` -> `@orkestrel/infer@0.0.1` and `train@50da0e7` -> `@orkestrel/train@0.0.1`, live on npm HTTP `200`, `RELEASE: LANDED`) are closed. Steps **6a–10** live in [ROADMAP.md](../../ROADMAP.md) (`#10–#35`) and [../train/ROADMAP.md](../../../train/ROADMAP.md) (`#6–#21`). The closed Steps 1–4 designs and the Step 2 probe diaries live in git at tag `v0.0.1` (`60bd63db`).

## Root Campaign Files

- [`tenets.md`](tenets.md) — non-negotiable engineering constraints, provenance rule, browser target, and campaign-folder rule.
- [`plan.md`](plan.md) — live Steps 6a–10 plan, sequence table, decisions, deferred index, practices, and current state.
- [`ledger.md`](ledger.md) — chronological campaign ledger.

## Active Post-v1 Research (Steps 6–10)

- [`research/ssd-paging.md`](research/ssd-paging.md) — Steps 6 & 8 positioned-slice OPFS/NVMe pager, MoE cold-expert paging, and `4B–9B+` LISA spill physics.
- [`research/clustering-moe.md`](research/clustering-moe.md) — MoE training & conditional `e-means` clustering (`>= 100,000` vectors).
- [`research/editing.md`](research/editing.md) — checked self-correction loop and Track B direct rank-1 weight edits.
- [`research/retraining.md`](research/retraining.md) — layer/head ablation, causal patching, and `diffWeights` error-prediction study.
- [`research/subjective.md`](research/subjective.md) — outside-data provenance/dedup (`FinQA`), `@orkestrel/interpret` read-back, and subjective pairwise preference training.
- [`research/outside.md`](research/outside.md) — external dataset intake policies and licensing checks.
- [`research/math-physics-frontiers.md`](research/math-physics-frontiers.md) — Step 5 Fable 5.2 + Carbon frontier map, literature equations, `P1`–`P7` fast-fail probe data, and GO/DEFER/KILL rulings.
- [`research/bottlenecks.md`](research/bottlenecks.md) — living non-hardware Quality & Performance Bottleneck Ledger (`0.0.1` baselines, zero-overhead `metric` event architecture, settled kills, regression alarms).
