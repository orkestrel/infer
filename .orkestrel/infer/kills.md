# Permanent `KILL` Ledger

Closed cuts at `0` active hours. Reopen a cut only with new falsifying evidence that breaks its recorded reason. Full offload probe numbers sit in [`research/offload.md`](research/offload.md).

## 1. Model, Study, and Adapter Cuts

| Cut Item | Date | Reason and Evidence |
| --- | --- | --- |
| `strict-ts-off` adapter (`refine2` `set1`) | `2026-12-28` | True regression: `gate` (`panel-d-240`) dropped `124 -> 83/240` (`+5/-46`, `-17.08 pp`, 95% CI `[-22.5, -11.67]`, `p = 2.33e-9`). Double-baking the trunk's `400` `sft/ts` rows caused JSON mode-collapse (`loss 0.13065 -> 0.21347`). Replaced by Hybrid `orkestrel.module-plan/v1` plus `AnswerMask` direct-TS fallback. |
| `363M` refinement track | `2026-12-27` | Superseded: parked in favor of pruning and distilling finished `refine2` (`1.06B`) down to `compact500m`. |
| `Q2` (`4B` vs `0.8B` local H2H) | `2026-12-28` | Superseded: gated a Colab adapter fit replaced by the `1.06B` flagship decision. `Gate B1` remains a locked yardstick. |
| `16M v2.3` and `nova400` | `2026-12-28` | Superseded by the flagship track; `16M-Final` (`96.11%` unseen, `0/240` unsafe) and `16M v2.2b` remain retained benchmarks. |
| `train #15` (`<10M` scratch + `Safe [3/2]` Padé) | `2026-12-08` / `12` | `microBinder` failed (`0.7778` bind, `26.32%` error, `1/24` zero-shot `permit36`; tiny `llama` `152.61 ms/ex`); `W-SCRATCH` retired Gate 4. |
| `v4` zero-shot `baseThink` and single-mode arms | `2026-12-09` / `10` | `baseThink` dominated by `baseDirect` (`23/60` vs `24/60`, `25` schema faults, `2×` slower); `v4.7` settled dual-only Horizon 3. |
| From-scratch pretraining at `0.8B` / `2B` / `4B` | `2026-12-12` | Local compute wall (`~5` / `~35` / `~130` laptop-years Chinchilla). |
| Sparse MoE trained from scratch at `<= 64M` | `2026-12-12` | Dispatch-bound at small sizes, zero paging benefit, and `*_shexp` tensors refused. |
| <a id="kill-rented-gpu"></a>External cloud/rented-GPU scratch training and Runpod spend | `2026-12-12` | Local-hardware rule for the archived `3.44M`–`64M` scratch ladder and permanent `\$0.00` Runpod policy (`[#kill-rented-gpu]` preserves the legacy `plan.md:237` anchor). Pre-paid Google Colab compute units remain authorized for `flagship` (`1.06B`/`compact500m`) adapter fits and Apache-2.0 teachers ([`tenets.md`](tenets.md)). |
| `W-RLVR` (local `SimPO`/`ORPO`/`RLVR`) | `2026-12-12` | `v5.3` holdout error `1.1% < 5%`, `0/180` unsafe, no dominant error class left. |
| Single-engine Claude-CLI-only review rule | `2026-12-28` | Superseded by `tenets.md` blind two-engine review rule (overriding `2026-12-21` `campaign-plan.md`). |
| `0.0.8`–`0.0.30` bottleneck backfill | `2026-12-28` | No regression alarm reads historical backfills; capture one fresh snapshot at `infer@0.0.31`. |
| Standalone `Arm A`, `Arm A S1`, Stage-2 Opt B, `K-S2` | `2026-12-14` | Archived `3.44M` Wave 4 controls (`0.73%` dev mirror collapse and `-2.0 pp` no-harm trigger). |
| `D-MECH-20` broad & narrowed Group A probe | `2026-12-11` | `0.36`–`0.67` AUROC miss across all signals on `400` Group A docs. |

## 2. Scope and Architecture Cuts

| Cut Item | Date | Reason and Evidence |
| --- | --- | --- |
| `infer #27` (`SSD/OPFS` dense & MoE pager) & `W-C5Q` | `2026-12-10` / `28` | Superseded under the `4B` ceiling by `#24` OPFS hot-swap and multi-bank WebGPU splitting (`2.66 GiB`, `23.26–24.20 tok/s`, `0` errors). |
| `W-MOE-1`, Dense-to-MoE upcycling, `granite3.1-moe:3b` | `2026-12-12` / `28` | Dense `0.8B` dual adapter and multi-bank `4B` GPU cleared `M5`; `4B–9B+` spill killed. |
| `C2` (`infer-pwa` diffusion UI) | `2026-12-28` | Diffusion frozen `2026-12-09`; `hearth` replaced `infer-pwa`. |
| `9B+` models, `SDXL`/`Flux`, diffusion LoRA | `2026-12-09` | Hard `4B` library ceiling; pure-TS text/structured scope. |
| Legacy `Qwen2.5`/`Qwen3`, HTTP daemon, Chromium RPC | `2026-12-09` | Library-only, DOM-free `src/core` WebGPU. |
| Heavy TMS ontology in `@orkestrel/memory` | `2026-12-09` | Memory stores observations; `@orkestrel/reason` computes verdicts fresh on recall. |
| `@orkestrel/agent` core multi-turn repair loop (`typedExit`) | `2026-12-08` | Missed `>= 50%` recovery bar (`18/41 = 43.9%`); retry stays caller-owned beside one-shot typed exit. |
| `W-TIERB` neural routing & `D-INFER-TIERC` `LookupMask` | `2026-12-10` | `0.65` acc / `0.2143` FPR / `3,228 ms` p95 vs `< 1 ms` lexical Tier A+; `LookupMask` lost consumer. |
| `@orkestrel/reason` false-conclusion widening / `'true'` strings | `2026-12-11` | Violates fail-closed logic; `LogicalResult.derived` replaces side-channels. |
| Modal backend in `kiln` | `2026-12-16` | Removed; Colab and Vertex only. |

## 3. Engine, Math Frontier, and Research Exclusions

- **Engine cuts:** Dynamic per-token `Ouro` early-exit in `Backbone`, backward `DP4A`, `#39` synthetic `5e-3` `dot4I8Packed` bar, phantom WGSL/WASM AST/DSL builder, `IL-E` WASM SIMD128 short UTF-16 scans (`182.73 ops/s`), load-time 4-row repacking, `P4` cross-layer stream, `q80MultiplyTile`, `dotQ6_KFast`, `q6kMultiplyTile`, `Memory64`, `P-clone`, `P-spin`, `P-tile`, `P-barrier`, `TB-18a` weight-space QR, `@orkestrel/wgsl` `W4` third-axis `place`.
- **Frontier cuts (`research/frontiers.md`):** Head-wide `U_256` Hadamard KV, Riemannian `ScaledGD` LoRA, Kahan 2-`BF16` third overlay, `Muon <10M` (`13.9×` worse than `AdamW`), `ΣΔ` KV noise shaping, live `F16`/Koopman `DeltaState`, `Shampoo`/`K-FAC`, reversible residual backprop, `α`-entmax, edge-`KAN`, bandit LISA.
- **Research exclusions:** Unchecked self-grading, unlabelled TTA, hosted proprietary outputs in fits, `MEND`/`SERAC`/`WISE`/`LASER`/pruning+retrain/evo merge/data-free spectrum predictor, SAEs/transcoders, `scanNumbers` concat beside frozen embeddings, codebook/KV clustering breaking llama.cpp interop.

## 4. Offload Cuts (`research/offload.md`)

- **`OFF-06` Fastfood / orthogonal RFF:** True fail vs linear `CompactHead` (`99.82%` / `90.98%` OOD beat RFF `D256` by `+3.04 / +33.04 pp` and `D512` by `+2.68 / +15.98 pp`).
- **`OFF-10` Dynamic Bloom filter:** Superseded by `Set` (`< 1M`), `XorFilter` (static sets, `9.84` vs `11.6` bits/key), and SQLite indexes (dynamic streams).
- **`OFF-35` Trap batch:** Keyless `BBHash`/`CHD`/`FST` (breaks fail-closed OOV check), duplicate RFC 8785 JCS (`canonicalStringify` exists in `@orkestrel/contract`), multi-column FD lattice (exponential).
- **Earlier probes:** `deflate-ncd` (`1,602 µs/q`, `0%` numeric recall), mean-pooled `refine1` depth `11`/`22` (`2/30` chance), `FWHT`/`FJLT` (`0.038` cosine error), equal-weight `RRF` (`60% -> 50%`), `4 KB` Count-Min Sketch (`34.37%` error), flat ASCII `Int32` Aho-Corasick.
