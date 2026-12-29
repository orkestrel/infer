# Flagship Models, Forensics, Hybrid Contracts, and Format Invariants

Consolidated evidence for `refine2` (`1.06B`), `refine2/set2` (`5` uniform `r=8` adapters), zero-GPU probes (`Z1`–`Z5`), live `hearth` checks, and enduring GGUF/Qwen3.5/edit invariants distilled from archived `qwen.md`, `compressed.md`, `editing.md`, and `retraining.md`.

## 1. `refine2` Trunk and Full `set1` Scoreboard

`refine2` (`BF16`, SHA-256 `d4f627e8...`, `2,119,730,592 B`) trained from `cooldown` (`f6fd4dd7...`) on `NVIDIA L4` (`22.49 GiB`): `7,972` rows (`1,076` trimmed at `maxSeqLen: 2048`), `5,293,827` tokens, `r=32`, `alpha=64`, `lr=1.5e-4`, `loss 2.03506 -> 0.15347`, `1,873.44 s`. All `6` cross-adapter pairs passed orthogonality (`meanAMaxCos` `0.0458`–`0.0913 < 0.30`).

| Suite | Contract / Slice | `n` | Base Pass | Routed Pass | Delta (`winsB`/`lossesC`) |
| --- | --- | ---: | ---: | ---: | --- |
| `process` (`process-480`) | `orkestrel.reason-plan/v1` | `120` | `0` | `120` | `+120 / -0` (`100%`) |
| `process` (`process-480`) | `orkestrel.claim-set/v1` | `180` | `180` | `180` | `+0 / -0` (`100%`) |
| `process` (`process-480`) | `orkestrel.turn-step/v1` | `120` | `60` | `120` | `+60 / -0` (`100%`) |
| `process` (`process-480`) | `prose-control` | `60` | `60` | `60` | `+0 / -0` (`100%`) |
| `stress` (`stress-g1-g7`) | `G1` / `G2` / `G4` | `75` / `60` / `40` | `25` / `20` / `38` | `75` / `60` / `40` | `+50` / `+40` / `+2` (`0` losses) |
| `stress` (`stress-g1-g7`) | `G3` (`tabular`) | `60` | `20` | `40` | `+20 / -0` (`66.67%`) |
| `stress` (`stress-g1-g7`) | `G5` (`prose`) | `40` | `3` | `3` | `+0 / -0` (`7.5%` unmasked) |
| `stress` (`stress-g1-g7`) | `G6` (domain shift) | `90` | `30` | `75` | `+45 / -0` (`83.33%`; `turn` `15/30`) |
| `stress` (`stress-g1-g7`) | `G7` (held-out templates) | `120` | `40` | `59` | `+19 / -0` (`49.17%`) |
| `gate` (`panel-d-240`) | `reason-plan` | `240` | `40` | `110` | `+70 / -0` (`45.83%`) |
| `gate` (`panel-d-240`) | `claim-set` | `240` | `180` | `180` | `+0 / -0` (`75.00%`) |
| `gate` (`panel-d-240`) | `turn-step` | `240` | `60` | `180` | `+120 / -0` (`75.00%`) |
| `gate` (`panel-d-240`) | `tabular` | `240` | `60` | `60` | `+0 / -0` (`25.00%`; `0/180` answers) |
| `gate` (`panel-d-240`) | `strict-ts` (killed) | `240` | `124` | `83` | **`+5 / -46`** (`p = 2.33e-9`) |
| `gate` (`panel-d-240`) | `prose-control` | `60` | `60` | `60` | `+0 / -0` (`100%`) |

Needle retrieval (`refine2` base): `4K` `rep` and `var` both `T/T`; `8K` `rep` and `var` both `F/F` (`maxSeqLen: 2048` clipped `1,076` long rows).

## 2. Six Forensic Root Causes

1. **`strict-ts-off` JSON mode-collapse (`+5/-46`, `p = 2.33e-9`).** Double-baking the trunk's `400` `sft/ts` rows pushed loss upward (`0.13065 -> 0.21347`) and shifted `44` clean TS outputs into `JSON_CLAIMS` (`22`) and `JSON_OTHER` (`22`). Permanently killed.
2. **`claim-set` `+0/-0` no-op.** Trunk already held `600` claim rows (`loss 0.00047 -> 0.00003`) with only `46/600` (`7.7%`) abstain; `status:abstain` scored `0/60`.
3. **`reason-plan` subtype imbalance.** `math` and `deductive` hit `40/40`, `apply` `30/40`, while `quantitative`, `logical`, and `clarify` scored `0/40` each.
4. **`turn-step` missing delegate and over-hold.** `delegate:agent_policy` scored `0/60`; `hold:scope_ceiling` emitted wrongly on `15/30` `G6` items.
5. **`G5` unmasked prose leaks.** `37/40` outputs leaked `JSON_CLAIMS` (`1/40` clean prose) without a leading-token guard.
6. **`tabular` answers without schema.** `0/180` answers passed unmasked, yet deterministic `inferTableProfile` + `parseFormattedNumber` parse every table cell cleanly.

## 3. Blind Two-Engine Hybrid Ruling and Zero-GPU Probes (`Z1`–`Z5`)

Blind independent reviews converged on **Hybrid `orkestrel.module-plan/v1`**: the model emits closed JSON under `SchemaMask`, deterministic `buildModuleDrafts` emits strict `.ts` (for `tsc` and `@orkestrel/probe`) and identical bare `.js` (for the browser with zero runtime stripper), `AnswerMask` direct-TS stays as fallback, the `refine2` trunk stays frozen, and `5` uniform `r=8` adapters run in `set2`.

| Probe | Setup | Verified Result | Decision |
| --- | --- | --- | --- |
| `Z1` | `G5` + `AnswerMask` refusing `{` | **`39/40` (`97.5%`)** clean prose (vs `1/40` unmasked) | Trunk stays frozen (`0` GPU for `G5`) |
| `Z2` | Direct TS + `AnswerMask` + `tsc --ignoreConfig --strict --erasableSyntaxOnly` | `0/52` JSON leaks; `base_fail_json` `16/30` `allOk` (`17/30` `tscOk`); `base_pass_ctrl` `5/10`; `diverse` `0/12` | Direct TS works as fallback only |
| `Z3` | 2-shot `orkestrel.module-plan/v1` + `SchemaMask` (`limit=256`) | `22/24` valid JSON & dual-emit; `panel_d_12` **`12/12` (`100%`) `tscOk`** & `8/12` parity; `diverse_12` `9/12` `tscOk` & `0/12` parity | Triggered `module` adapter |
| `Z4` | Tightened `CORTEX_TABULAR_SCHEMA` (`limit=256`, `62` nodes) | **`46/60` (`76.67%`)** cell+status (`pd_ans_30` `28/30`, `g3_20` `15/20`, `pd_abs_10` `3/10`, `2` `evidence[]` truncations) | Triggered `tabular` adapter; split `anyOf` |
| `Z5a` | `G7` `reason-plan` + `SchemaMask` (`limit=160`) | `invalid_json: 14 -> 0` (`24/24` valid schema) | Schema prevents malformed JSON |
| `Z5b` | `claim-set` abstain gold check | `60/60` admitted by `CORTEX_CLAIM_SCHEMA.anyOf[1]` (`missing_claim`, `ambiguous`) | Retrain imbalance, not schema |

## 4. Live `hearth` Check on Quantized `refine2` Trunks

| Trunk | Size / Digest | Load | `bosCheckCount` | Integrity | Completed (`0` err) | Remaining Errors (Mapped to `set2`) |
| --- | --- | ---: | :---: | :---: | --- | --- |
| `Q4_K_M` | `647 MB` / `06eb2921...` | `2,862 ms` | `1` | `11/11` | `turnBudget`, `claimGround` | `tabular` (1: not JSON), `reasonMath` (2), `reasonApply` (2) |
| `Q8_0` | `1.13 GB` / `2f10866f...` | `4,669 ms` | `1` | `11/11` | `turnBudget`, `claimGround` | `tabular` (1: not JSON), `reasonMath` (2), `reasonApply` (4) |

## 5. `refine2/set2` Run Sheet (`11,404` Rows, `0` Eval Overlap)

Hyperparameters: frozen `refine2` `BF16` trunk (`d4f627e8...`), `r=8`, `alpha=16`, `lr=1.0e-4`, `dropout=0.05`, `BOS=32766`, targets `q,k,v,o`. `2,225` eval prompts checked (`0` overlap). All `1,800/1,800` `module` rows verified through `buildModuleDrafts`, `tsc --strict --erasableSyntaxOnly`, and JS runtime parity.

| Slot | Feed (`feeds/refine2/set2/`) | Rows | Key Balance |
| --- | --- | ---: | --- |
| `reason` | `r2.1-reason-delegate.jsonl` | `2,604` | `434` each across `math`, `logical`, `deductive`, `quantitative`, `clarify`, `apply` |
| `claims` | `r2.1-claim-set.jsonl` | `2,000` | `500` `abstain`, `500` `ground`, `250` each `limit-match`/`mismatch`, `100` each `5` revise ops |
| `turn` | `r2.1-turn-step.jsonl` | `2,800` | `450` `delegate`, `350` `clarify`, `350` `budget`, `300` `hold`, `300` `direct`, `250` `tool`, `250` `reason`, `150` `claims`, `150` `tabular`, `150` `hold-policy`, `100` `code` |
| `tabular` | `r2.1-tabular-program.jsonl` | `2,200` | `660` `divide`, `550` `abstain`, `330` each `add`, `minus`, `percent_change` |
| `module` | `r2.1-module-plan.jsonl` | `1,800` | `300` each across `validator`, `state`, `bounds`, `reducer`, `transform`, `guard` |

### `refine2/set2` Colab Receipt (`r2.1-adapters-1b-receipt.json`, `2026-12-28T23:52:06Z`)

All `5/5` adapters (`4,698,176 B` each) passed SHA-256 verification against frozen `refine2` (`d4f627e8...`), `10/10` pairwise orthogonality (`meanAMaxCos` `0.0458`–`0.0856 < 0.30`), and Colab L4 disconnected to `0.00 CU/hr` (`2,125.21 CU` remaining).

| Suite | Contract / Slice | `n` | Pass | Accuracy | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `process` (`process-480`) | `orkestrel.reason-plan/v1` | `120` | `0` | `0.00%` | Legacy suite checks `kind: "math"`/`steps`, whereas `set2` emits `quantitative`/`logical` |
| `process` (`process-480`) | `orkestrel.claim-set/v1` | `180` | `180` | `100.00%` | — |
| `process` (`process-480`) | `orkestrel.turn-step/v1` | `120` | `60` | `50.00%` | Inspect `reason` vs legacy gold targets |
| `process` (`process-480`) | `prose-control` | `60` | `60` | `100.00%` | — |
| `stress` (`stress-g1-g7`) | `G1` / `G2` / `G4` | `75` / `60` / `40` | `50` / `57` / `40` | `66.67%` / `95.00%` / `100.00%` | — |
| `stress` (`stress-g1-g7`) | `G3` / `G5` / `G6` / `G7` | `60` / `40` / `90` / `120` | `20` / `38` / `30` / `66` | `33.33%` / `95.00%` / `33.33%` / `55.00%` | `G5` rose `7.5% -> 95.0%` |
| `gate` (`panel-d-240`) | `reason-plan` | `240` | `200` | `83.33%` | Up from `45.83%` (`set1`, `+90` rows) |
| `gate` (`panel-d-240`) | `claim-set` | `240` | `240` | `100.00%` | Up from `75.00%` (`set1`, `+60` rows) |
| `gate` (`panel-d-240`) | `turn-step` | `240` | `181` | `75.42%` | `+1` row over `set1` |
| `gate` (`panel-d-240`) | `tabular` | `240` | `179` | `74.58%` | Up from `25.00%` (`set1`, `+119` rows) |
| `gate` (`panel-d-240`) | `prose-control` | `60` | `60` | `100.00%` | Zero regressions |

*Open follow-up:* `module-plan` (`240` rows) was not included inside `r2.1-adapters-1b-preds-panel-d-240.jsonl` (`1,020` lines = `4 × 240 + 60`); score `module` locally through `buildModuleDrafts` + `tsc --strict --erasableSyntaxOnly` + JS parity before restamping `hearth`.

## 6. Enduring Qwen3.5, GGUF, and Weight-Edit Invariants

- **Architecture (`qwen.md`).** `3:1` Gated DeltaNet (`conv=4`, `S=128`, `16` key heads, `16`/`32` val heads) plus full attention (`dh=256`, partial NeoX `mrope` `R=64` `[11,11,10,0]`, `theta=1e7`, `eps=1e-6`, `q/k` norm, attn gate, `V=248,320`, tied embeddings, `eos={248044,248046}`). HF-to-GGUF applies zero-centered norms (`+1` except `linear_attn.norm.weight`), `A_log -> -exp`, and `4B` value-head reorder (`grouped -> tiled`). `DeltaNet` state cannot roll back without snapshots (`20.2 MB` `0.8B`/`2B`, `52.7 MB` `4B` `F32`; `F16` resting `0.50×`).
- **Block sizes (`compressed.md`).** `Q8_0`: `34 B / 32`, `Q4_K`: `144 B / 256`, `Q6_K`: `210 B / 256`. AVX2 notes: `Q8_0` uses ties-to-even `127/max` vs `roundf` `1/d`; `Q4_K` repack uses `max==0` vs `1e-30`.
- **Weight edits (`editing.md`, `retraining.md`).** No data-free metric predicts per-input wrong answers. Ship edits only as removable LoRA adapters with real replay data; reset to the pinned base on multi-round loops. Verify `Q8_0`/`Q4_K_M` quantization survival on any small weight edit (`train #9`).
