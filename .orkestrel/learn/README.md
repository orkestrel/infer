# Campaign Index (`.orkestrel/learn/`)

Step 2 (`bb24b76`, tag `learn-step2-closed`, `VERDICT: PASS`), Step 3 (`f85c7438` / `train` `7f0bea4`, `VERDICT: PASS`), and Step 4 (`485abdae` / `train` `5a2d038`, `VERDICT: PASS`) are closed. **Step 5** (renaming `@orkestrel/learn` -> `@orkestrel/infer`, adopting the latest published `@orkestrel/*` wave, verifying fresh-clone release gates + consumer smoke run, and publishing `@orkestrel/infer@0.0.1` and `@orkestrel/train@0.0.1`) is **active**, while Steps 6–10 live in `ROADMAP.md` (`#10–#35`) and `../train/ROADMAP.md` (`#6–#21`). Per user direction (`tenets.md`), `.orkestrel/learn/` remains in place until Step 6 migrates active post-v1 records to `.orkestrel/infer/` and `studies/`.

## Root Campaign Files

- [`tenets.md`](tenets.md) — non-negotiable engineering constraints, provenance rule, browser target, and `.orkestrel/learn/` transition rule.
- [`plan.md`](plan.md) — live Steps 5–10 plan, sequence table, decisions, deferred index, practices, and current state.
- [`ledger.md`](ledger.md) — chronological campaign ledger.

## Designs (Steps 2–4 Shipped Records)

- [`designs/both-hosts.md`](designs/both-hosts.md) — Step 2 full-host Qwen3.5 & quantized compute design.
- [`designs/prepare-finetuning.md`](designs/prepare-finetuning.md) — Step 3 template, LoRA adapter, PEFT/GGUF, and checkpoint design.
- [`designs/step4-scope-audit.md`](designs/step4-scope-audit.md) — Step 4 scope reconciliation across `@orkestrel/infer` and `@orkestrel/train`.
- [`designs/finetune-and-perf.md`](designs/finetune-and-perf.md) — Step 4 backward pass, WebGPU kernels, `BatchScheduler`, and `Finetuner` architecture.

## Active Post-v1 Research (Steps 6–10)

- [`research/ssd-paging.md`](research/ssd-paging.md) — Steps 6 & 8 positioned-slice OPFS/NVMe pager, MoE cold-expert paging, and `4B–9B+` LISA spill physics.
- [`research/clustering-moe.md`](research/clustering-moe.md) — MoE training & conditional `e-means` clustering (`>= 100,000` vectors).
- [`research/editing.md`](research/editing.md) — checked self-correction loop and Track B direct rank-1 weight edits.
- [`research/retraining.md`](research/retraining.md) — layer/head ablation, causal patching, and `diffWeights` error-prediction study.
- [`research/subjective.md`](research/subjective.md) — outside-data provenance/dedup (`FinQA`), `@orkestrel/interpret` read-back, and subjective pairwise preference training.
- [`research/outside.md`](research/outside.md) — external dataset intake policies and licensing checks.
- [`research/math-physics-frontiers.md`](research/math-physics-frontiers.md) — Step 5 Fable 5.2 + Carbon frontier map, literature equations, `P1`–`P7` fast-fail probe data, and GO/DEFER/KILL rulings.
- [`research/bottlenecks.md`](research/bottlenecks.md) — living non-hardware Quality & Performance Bottleneck Ledger (`0.0.1` baselines, zero-overhead `'trace'` telemetry architecture, settled kills, regression alarms).
