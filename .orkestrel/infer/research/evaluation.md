# Evaluation Rules, Extraction Discipline, and Holdout Gates

Distilled from archived `neurosymbolic.md`, `subjective.md`, `bottlenecks.md`, `browser-1b-v3-eval-spec.md` (`v3.1`), and `eval-hardening-ruling.md`.

## 1. Core Architectural Law

**Weights route values and never carry them.** `F32` overflows cents at `\$167,772.16`, `RMSNorm` and quantized KV corrupt exact registers, and smooth softmax destroys Strong Kleene `unread`. Standard and Orkestrel-native tracks stay decoupled; `@orkestrel/infer` and `@orkestrel/train` never import `reason` or `interpret`.

## 2. Seven Extraction Study Rules

1. Single-variable amendment per comparison.
2. Unlabeled grounding (`abstain: true` forces numeric slots `null`).
3. Matched-budget control arm.
4. Split isolation (`0` exact, `8`-gram, and `13`-gram overlap).
5. Unseen-domain holdout slice.
6. Per-item trace persisted for every scored prediction.
7. Local provenance (`80%+` symbolically generated and deterministically checked).

Symmetric phrasing paired with a number-blind BoW chance check (`<= 0.65`) guards against template shortcuts. `SchemaMask.force` and `SpanMask` enable zero-cold-prefill re-entry.

## 3. Promotion Gates, Admission Limits, and Telemetry

- **Four-part conjunctive McNemar gate:** `n = 240–300` (floor `200`), exact two-sided `p < 0.05`, `b - c >= max(8, ceil(0.04 * n))`, `c <= floor(0.02 * n)` with `0` `guard`-suite regressions, and `b + c >= 8`.
- **Quantized admission (`ADMISSION_LIMITS.quantized`):** Per-format `Q8_0`/`Q4_K_M` KL, logit, and match bars plus `>= 24` windows (`<= 128` tokens) for `wasm32`. Decouple `SFT_FORGETTING_BREACH` (`> 0.35` nats or `> 3%` BPB).
- **Unsafe accounting and dev cap:** Emit `orkestrel.transparency-card/v1`, track `emitted`, `constrained`, and `committed` unsafe counts separately with `credited: 0`, and cap `dev-eval-ledger.ndjson` at `20` reads. Negative-flip bound: Hanley-Lippman-Hand `3/N` at `0` flips (95% confidence).
- **Demoted saturated suites:** `openSchemaHeld`, `openSchemaCrossedDev`, `Clean200`, `q2L1Dev`, `confirmConflict30`, extraction `Funnel defer`.
- **Subjective gating:** Objective checks (`correct`, `concise`, `direct`) are rule tests, not subjective training. Gate subjective adapters behind sealed objective reads using both-orders judging, length matching/regression, perturbation sets, and bootstrap CIs keeping `row.group` pairs inside one fold.
- **Performance telemetry:** Opt-in `@orkestrel/emitter` `metric` event (`emitter.count('metric') > 0`, `< 1 ns` off-path). Record `5`-run medians with host keys and `FIRST_BAND [0.8, 1.25]`; alarm at `max(5%, 2 * spread)`, `0`-ULP on `strict: true`, and `>= 99.5%` decisive Ollama agreement on `strict: false`.

## 4. `v3.1` Holdout Registry Gates (Pre-Seal Blockers)

- Populate empty `G2`, `G4`, `G5`, and `ledger-c` manifests (`0` entries on `2026-12-28`; `G3` holds `455,162` repo families, `114,374` blocked).
- Enforce `D5` disjoint seed ranges (`train`, `monitor`, `dev`, `sealed`, `shadow`), `0` lineage exceptions on `v3`/`G3`/`G5`, `G5` negative-base rule, `dev-read` penalty formula, and `v2` envelope-only guard.
- Run the `Rung-1` blinded keyed guard to `pass` before sealing `v3` or spending `Look 1/2`.
