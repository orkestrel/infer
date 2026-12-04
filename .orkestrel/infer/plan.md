# `@orkestrel/infer`, `@orkestrel/train`, and `@orkestrel/wgsl` Post-`0.0.5` Plan

## Goal

Complete the remaining Track A milestones across `@orkestrel/infer`, `@orkestrel/train`, and `@orkestrel/wgsl`: ship `@orkestrel/wgsl@0.0.3` (`WGSLBatch.copy`, `WGSLBatch.clear`, and `WGSLSession` `resolveOptions`), close `M4` (migrating `GraphicsForward` and `GraphicsBackward` onto `@orkestrel/wgsl@^0.0.3` -> next `@orkestrel/infer` release), prove live Ollama `granite3.1-moe:1b-instruct-q4_K_M` parity (`#21`) and `@orkestrel/study@0.0.34` digest alignment (`#15`), settle Step `8c-2` (`#39`) on real GPU measurements, and complete Waves `2A`, `3A`, and `3B` (`FinQA`, `tev1:0.8b`, checked self-correction, and subjective preference training -> next `@orkestrel/train` release). Under `tenets.md`'s standing campaign-folder exception, the joint post-v1 plan stays in `.orkestrel/infer/plan.md` until Track A closes.

## Exit criterion

Track A closes when every item in the following list holds:

- `@orkestrel/wgsl@0.0.3` is live on npm (`prepublishOnly` and `service:dawn` green), and `M4` completes `GraphicsForward` and `GraphicsBackward` migration in `@orkestrel/infer` with `0`-ULP sealed digest invariance, bit-equal backward losses, `PassBindCache` and `BackwardPassBatch` removed upon user confirmation, and `ROADMAP.md` item 12 retired.
- `@orkestrel/infer` `tests/services/ollama/` proves live `granite3.1-moe:1b-instruct-q4_K_M` sealed parity (`#21`) and adopts `@orkestrel/study@0.0.34` set digests (`#15`).
- Step `8c-2` (`#39`) passes or closes on its `PROBE-FIRST` GPU timestamp gate, and if `GO`, ships promoted forward-only `dot4I8Packed` + conditional Split-K `M = 1` GEMV on `@orkestrel/wgsl`.
- Waves `2A` (`Step 7b-3`: `FinQA` `#6`, `tev1:0.8b` `#25`, live `train #16`), `3A` (`Step 10a` with user variant review), and `3B` (`Step 10b` / `train #7` -> next `@orkestrel/train` release) pass their sealed evaluations, dual blind audits, and publication gates without moving any sealed objective reading.

## Repositories

- **`@orkestrel/infer`:** `https://github.com/orkestrel/infer.git`
- **`@orkestrel/train`:** `https://github.com/orkestrel/train.git`
- **`@orkestrel/wgsl`:** `https://github.com/orkestrel/wgsl.git`
- **`@orkestrel/study`:** `https://github.com/orkestrel/study.git`
- **`@orkestrel/interpret`:** `https://github.com/orkestrel/interpret.git`
- **`@orkestrel/pdf`:** `https://github.com/orkestrel/pdf.git`
- **`@orkestrel/template`:** `https://github.com/orkestrel/template.git`
- **`@orkestrel/worker`:** `https://github.com/orkestrel/worker.git`
- **`@orkestrel/agent`:** `https://github.com/orkestrel/agent.git`
- **`@orkestrel/scaffold`:** `https://github.com/orkestrel/scaffold.git`
- **`infer-pwa`:** `https://github.com/orkestrel/infer-pwa.git` *(example integration playground application; never published to npm)*

## Governing skills

- `orkestrel-scout` governs each absorb round and pre-brief census.
- `orkestrel-harden` governs implementation units, enforcing `Checkpoint A` non-author ratification immediately after `*/types.ts` edits and one single final `Document` pass after implementation converges (zero wording findings during implementation audits).
- `orkestrel-matrix` governs explicit discriminated state unions and Markdown transition matrices.
- `orkestrel-dispatch` and `orkestrel-parallel` govern launch briefs, `sweep.ts`, and serialized solo execution lanes.
- `orkestrel-falsify` governs blind audits under the two-engine cap.
- `orkestrel-publish` governs release gates, `steps.ts`, and OTP publication windows.
- `orkestrel-debrief` governs post-milestone retrospectives and folder retirement.

## Claims and release bar

- Every `0.0.1` and `0.0.5` sealed digest remains bit-identical (`0`-ULP invariance) across CPU/WASM and Chromium WebGPU (`strict: true`).
- `scaffold surface` reports `0` collisions, and online `scaffold audit` reports `0` drifted files within each package's declared canon scope before release.
- Every release verifies `steps.ts` (`format:check`, `lint:check`, `check`, `build`, serial `test:src:*`, `test:policy`, `test:config`, `test:setup*`, `test:guides`, `test:distribution -- --mode release`, and relevant `test:service:*`), clears blind two-lane falsification under the two-engine cap (`orchestration.md`), completes its single final `Document` pass, and obtains explicit user approval and OTP before `npm publish`.

## Open debrief carriers

Per `.claude/rules/campaign.md` § Start a session (`D93`, `D106`, and `D1–D115` reconciliation in `.orkestrel/debrief.md`):

- **`D93` (open pending user approval):** spare Ollama `Qwen3.5` recordings remain in the checkout's scratch directory waiting for user deletion confirmation.
- **`D106` (open runtime discipline):** verify post-final-commit `steps.ts` chain completeness at every release gate (enforced on `@orkestrel/wgsl@0.0.1`, `@orkestrel/infer@0.0.5`, and `@orkestrel/train@0.0.5`).
- **Brief stopgap:** while `@orkestrel/infer` and `@orkestrel/train` remain pinned to their current canon floor ahead of the separate fleet `@orkestrel/contract@^0.0.29` / `@orkestrel/scaffold@^0.0.155` wave (which already reached `@orkestrel/wgsl` `0.0.2`), every brief explicitly carries `@orkestrel/scaffold@0.0.155` process requirements (`Checkpoint A`, single final `Document` pass, two-engine cap, explicit state-machine matrices, and zero shell file writes).

## Sequence

Closed Steps `1`–`8c-1`, `wgsl@0.0.1` (`3200702` + fleet `0.0.2` `266d440`), `interpret@0.0.31`, `study@0.0.34`, `pdf@0.0.1`, `infer@0.0.5`, `train@0.0.5`, and `infer-pwa` OPFS/UI updates are removed from this active schedule and cited in `§ State`. Open remaining phases proceed in dependency order (`M4-probes`, `Step 8b-2 live`, `Step 8c-2 probe`, and `Wave 2A` run in parallel across checkouts while serializing GPU and Ollama tickets through one execution lane):

| Order | Phase | Package & Roadmap | Holds | Hours | Checkpoint A | Riskiest part |
| --- | --- | --- | --- | --- | --- | --- |
| `1` | **`M4-probes`** | `infer` -> `wgsl` | Three read-only counting probes: steady storage `createBindGroup` count, backward dispatches vs uniform slab capacity, and Node multi-extension render check | `0.5–1.0` | No | Dynamic storage offset churn on KV/decode |
| `2a` | **`Step 8b-2 live`** | `infer` (`#21`, `#15`) | Live Ollama `granite3.1-moe:1b-instruct-q4_K_M` (`834 MB`) sealed parity under `tests/services/ollama/` plus `@orkestrel/study@0.0.34` set-digest adoption | `3.0–5.0` | No | Router lookahead and expert quantization parity |
| `2b` | **`Step 8c-2 probe`** | `infer` (`#39`) | Standalone read-only solo GPU decode timestamp profile and `dot4I8Packed` micro-probe (`0` `src/` edits; establishes per-program `M4` timing baseline) | `2.0–3.5` | No | `quantizeAct` dispatch overhead on `B = 1` decode |
| `2c` | **`Wave 2A`** *(parallel)* | `train` / `studies` (`Step 7b-3`: `train #6`, `infer #25`, live `train #16`) | `FinQA` 5-stage outside-data pipeline, 3 `tev1:0.8b` sealed reads, and live `executeCheckedCorrection` over published `interpret@0.0.31`, `infer@0.0.5`, and `train@0.0.5` | `8.5–11.0` | No | Provenance, 13-word overlap, and contamination |
| `3` | **`wgsl 0.0.3`** | `wgsl` | Add `WGSLBatch.copy`, `WGSLBatch.clear`, and `WGSLSession` `resolveOptions` (plus any probe-triggered Track B item), update `session.md` matrix, run Dawn suite/bench/audit, publish with OTP | `3.5–5.0` | Yes | Mid-pass copy/clear barrier and pass coalescing parity |
| `4` | **`M4` -> next `infer`** | `infer` (`#12`) | `M4a` types + matrix check -> `M4b` `GraphicsForward` -> `M4c` `GraphicsBackward` -> `M4d` legacy deletion (`PassBindCache`, `BackwardPassBatch`, helper/template cleanup) + final `Document` pass + bounded `orkestrel-debrief` round | `11.0–15.0` | Yes | `GraphicsBackward` (`5,730+` lines plus MoE) parity and slab flush share |
| `5` | **`Step 8c-2 promote`** | `infer` (`#39`) | Gated on `2b` `GO` + `4` (`M4`): promote forward-only `dot4I8Packed` activation quantization and conditional Split-K `M = 1` GEMV onto `@orkestrel/wgsl` | `4.0–6.0` | Yes | `strict: false` accuracy and multi-extension fragment split |
| `6` | **`Wave 3A`** | `studies` (`Step 10a`) | Two-stage local `@orkestrel/infer` rewrite -> hardened `Narrator.verify` probe with **user review of candidate variant strings** | `4.0–5.5` | No | Variant yield and held-out-frame bootstrap separation |
| `7` | **`Wave 3B` -> next `train`** | `train` (`Step 10b`: `train #7`) | Subjective head (`pick`/`fit`/`judge` + order/length-bias sweeps) and reference-free `ORPO`/`SimPO` (`prefer`) over verified style pairs | `12.0–17.0` (+human) | Yes | Preserving 100% of sealed objective scores |

## Decisions

Surviving architectural and workflow rulings across `2026-11-28` through `2026-12-04`:

- **Two-package plan location (`2026-12-04`):** Under `tenets.md`'s standing campaign-folder exception, the active Track A sequence for `@orkestrel/infer` and `@orkestrel/train` stays in `.orkestrel/infer/plan.md` until post-v1 work closes, alongside `@orkestrel/wgsl` `.orkestrel/wgsl/plan.md`.
- **`@orkestrel/wgsl@0.0.3` prerequisite (`2026-12-04`):** `GraphicsForward` and `GraphicsBackward` require `WGSLBatch.copy` and `WGSLBatch.clear` for mid-batch buffer copies/clears and single-staging multi-window readback coalescing. Because `@orkestrel/wgsl@0.0.2` (`266d440`) holds the fleet `contract@^0.0.29` / `scaffold@^0.0.155` visit, ship `0.0.3` (`WGSLBatch.copy`, `WGSLBatch.clear`, and `WGSLSession` `resolveOptions`, plus any gap confirmed by `M4-probes`) before `M4`, giving `GraphicsForward` and `GraphicsBackward` one `WGSLSession` per class over the borrowed `GPUDevice`.
- **`M4` before `Step 8c-2` promotion (`2026-12-04`):** Run the read-only `8c-2` GPU decode timestamp profile and `dot4I8Packed` probe ahead of `M4` (zero `src/` edits, establishing a per-program timing baseline while `infer` owns compute passes), and execute any `src/` `8c-2` promotion strictly after `M4` closes so zero throwaway code hits `compilePassShader` or `PassBindCache`.
- **`#21` live Ollama `granitemoe` and `#15` before `M4` (`2026-12-04`):** Run live Ollama `granite3.1-moe:1b-instruct-q4_K_M` parity (`tests/services/ollama/`) and adopt `@orkestrel/study@0.0.34` set digests (`#15`) ahead of `M4` so `M4` preserves a sealed live MoE reference bit-identically.
- **`PassBindCache` fleet name ownership (`2026-12-04`):** Keep `PassBindCacheOptions` in `@orkestrel/infer@0.0.5` under `.claude/rules/names.md` § Fleet name ownership (`0` collisions, `{Entity}Options` form), and remove `PassBindCache` plus `BackwardPassBatch` in `M4` (`0` external consumers in `@orkestrel/train` and `infer-pwa`) upon user confirmation.
- **Fleet `contract@^0.0.29` / `scaffold@^0.0.155` boundary (`2026-12-04`):** Keep Track A (`wgsl@0.0.3`, `infer`, `train`) decoupled from the separate fleet `resolveOptions` adoption wave on `@orkestrel/infer` and `@orkestrel/train` (deferred with owner `Fleet wave / user`) so constructor signature churn never mixes into `M4` or `Wave 2A`; `@orkestrel/wgsl` already received `@orkestrel/contract@^0.0.29` / `@orkestrel/scaffold@^0.0.155` in `0.0.2` (`266d440`) and adopts `resolveOptions` in `0.0.3`.
- **Small-model vision, Chromium target, and PWA boundary (`2026-11-30`):** Target **100M–1.5B** pure-TypeScript specialization (`4B` quantized desktop inference only), keep general 135M–1B+ pretraining out of scope, target Chromium-family browsers (`Chrome`, `Chromium`, `Edge`), and keep `infer-pwa` in its own private example repository (never in `@orkestrel/train`, `tests/`, or npm).
- **Provenance and local edits (`2026-11-29`):** Zero hosted-model text or labels enter fits (`research/outside.md`), and shipped base/adapter edits come strictly from local execution; `@orkestrel/agent` uses default options with zero Ledger logic; telemetry uses `@orkestrel/emitter`'s opt-in `metric` event (`trace` stays exclusive to `traceHead`/`traceSections`).
- **JPEG fixtures (`2026-11-28`), standalone PDF (`2026-12-02`), and settled cuts (`2026-12-03`):** Use verified public JPEG fixtures (no JPEG encoder npm dependency); `@orkestrel/pdf@0.0.1` owns pure-TS PDF extraction (`pdfium` stays test oracle only); performance pauses obey the `"Works well first, limits later"` settlement rule.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Sealed digests | Any moved sealed digest (`0.0.1` or `0.0.5`) or backward loss drift stops the unit | None; the change is wrong |
| Template | The admitted feature list (`guides/infer.md` § Chat templates) | An adopted model template uses a refused feature |
| Agreement | One repair round on `#21` live `granitemoe`, then a design question | A planted control passes |
| Numerics | Decisive disagreement against Ollama or TypeScript reference (`guides/infer.md`) | Non-decisive margins are reported, never stops |
| `M4` speed & flushes | `M4` step median past `1.02x` or uniform slab flushes past `5%` of `batch.submit` wall time | One repair round, then Track B slab growth or coalesced readout ruling |
| `Step 8c-2` probe | `Q8_0 < 1.20x` AND `Q4_K < 1.35x`, `maxLogitDiff > 5e-3`, or any `tev1:0.8b` accuracy drop | None; record `KILL` or close |
| `Wave 2A` intake | Any `FinQA` row triggers `scanSealedOverlap` (13-word overlap) or lacks provenance | Replace non-compliant row from verified non-hosted source |
| `Wave 3A` & `Wave 3B` | `Narrator.verify` false-pass `> 0.5%`, rejected variant strings, or ANY sealed objective score regression under `prefer` | User variant signoff (`Wave 3A`); none if `prefer` moves objective scores |

## Deferred

Each item is anchored in `ROADMAP.md` (`#10–#40`), `@orkestrel/train` `ROADMAP.md` (`#6–#17`), or `@orkestrel/wgsl` `.orkestrel/wgsl/plan.md`. Zero hours are committed until its trigger reads true.

| Item | Trigger | Owner |
| --- | --- | --- |
| Fleet `@orkestrel/contract@^0.0.29` / `@orkestrel/scaffold@^0.0.155` `resolveOptions` wave across `infer` and `train` | Separate fleet wave opens on `@orkestrel/infer` and `@orkestrel/train` (`wgsl` `0.0.2` `266d440` already bumped dependencies; `wgsl@0.0.3` adopts `resolveOptions`) | Fleet wave / user |
| `infer-pwa` `resolveOptions` alignment across app browser/server constructors | User schedules tiny standalone playground hardening pass | User / `infer-pwa` |
| `@orkestrel/infer` `#37` shared image, codec, and byte-source extraction evaluation beside `@orkestrel/pdf@0.0.1` | Next `@orkestrel/codec` wave opens | `@orkestrel/infer` / `@orkestrel/codec` |
| `@orkestrel/infer` `#28` `@orkestrel/template` `1e400` alignment and `#13` `joinBytes` cleanup | `@orkestrel/template > 0.0.20` or `@orkestrel/codec` release | `@orkestrel/template` / `@orkestrel/codec` |
| `@orkestrel/infer` `#14` shared `DIGEST_PATTERN`, `#18` shared stream/sampler, and `@orkestrel/tool` `items` | Second runtime consumer or upstream `@orkestrel/tool` change | `@orkestrel/infer` |
| `@orkestrel/agent` `Message.images` / `DocumentInput` PDF overload and judge relay | Coordination with `@orkestrel/agent` | `@orkestrel/agent` |
| `@orkestrel/train` `e-means` clustering (`research/clustering-moe.md`) | Planned task groups at least `100,000` vectors | `@orkestrel/train` |
| Track B `#20` ablation/patching + `@orkestrel/train` `#9` rank-1 edit + `#11` spectral study | Sealed read isolates an error class unresolved by an adapter fit | `@orkestrel/infer` / `@orkestrel/train` |
| Track B `#27` / `@orkestrel/train` `#17` SSD/OPFS capacity-multiplier streaming (`4B–9B+` LISA / cold MoE) | Active model or LISA fit exceeds resident device memory | `@orkestrel/infer` / `@orkestrel/train` |
| Track B `@orkestrel/train` `#15` (`<10M` scratch micro-models + `Safe [3/2]` Padé) and `#18` importance-sampled LISA | Concrete custom `<10M` scratch consumer or scheduled LISA pass | `@orkestrel/train` |
| Track B `#19` image generation and `#26` `Qwen3.5` Safetensors base loader | Explicit user word after Track A closes | `@orkestrel/infer` |
| Track B `#29` runtime speed limits (`SmolLM2-135M`, `4B` GPU, `M_knee = 32`, Varentropy `k >= 4`, `(3d)` WASM futex/spin) | Explicitly reopened after Track A functional completion | `@orkestrel/infer` |
| Track B `#35` `U_32` `'Q4_0'` KV cache and `#40` architecture/GPU deferrals (`blocks`/`schedule`/`step`, Sparse Upcycling, `Ouro`/`Zamba2`/`Huginn`, `(3g)` subgroup matrix, `(3b)` indirect verify) | Empirical KV/GEMM share or upstream `llama.cpp` + W3C WebGPU triggers | `@orkestrel/infer` |

## Permanent `KILL` ledger

Each entry is closed at `0` hours and must not reopen.

| Cut item | Reason |
| --- | --- |
| Dynamic per-token `Ouro` early-exit inside `Backbone` | Leaves KV cache and `DeltaCache` rows unwritten for subsequent full-depth tokens, breaking paged KV invariants |
| `(3e)` Internal phantom-typed WGSL/WASM AST/DSL shader builder | Cannot catch algorithmic or barrier defects; standalone `@orkestrel/wgsl` declarative linker replaces `#12` outside this cut |
| Backward `DP4A` (`dot4I8Packed` on gradients) | 8-bit gradient quantization cannot hold the `1.27e-6` loss parity bar |
| Elementwise backward fusion, padding-free sequence packing, and redundant tiled cross-entropy | Elementwise ops hold `1.58%` GPU share; `GraphicsBackward` runs 1 sequence per step; online cross-entropy ships at `VOCABULARY_STRIP = 16_384` |
| Bundled headless Chromium RPC bridge inside `@orkestrel/infer/server` | Adds runtime Playwright dependency and IPC overhead; DOM-free `src/core` WebGPU seam serves both hosts directly |
| `2026-12-02` `math-physics-frontiers.md` cuts | Head-wide `U_256` Hadamard KV (`P1` crest inflation), Riemannian `ScaledGD` LoRA (`AdamW` won `3.3x`), Kahan 2-`BF16` third overlay, and `Muon` on `<10M` micro-models (`13.9x` worse than `AdamW`) |

`guides/infer.md` § Deferred and limits and `@orkestrel/train` `guides/train.md` § Deferred and limits hold runtime limits and triggers.

## Practices

Project-specific rules beside `@orkestrel/scaffold@0.0.155` (`AGENTS.md`, `.agents/orchestration.md`, `.claude/rules/*`, `.agents/skills/*`):

- **Design cap & checkpoints:** Stop after `*/types.ts` edits at **Checkpoint A** (`npm run check`, `scaffold surface` `0` collisions, non-author ratification) before implementation edits. Run one single final `Document` pass after implementation converges (zero wording findings during implementation audits). Keep independent audits strictly within the two-engine cap (`orchestration.md`).
- **State machines (`orkestrel-matrix`):** Express multi-flag lifecycles as explicit discriminated single-word unions backed by Markdown transition matrices under `tests/fixtures/matrices/`.
- **Serialized GPU and Ollama runs:** Serialize all WebGPU timing and live Ollama runs across checkouts and worktrees (`lane.ts --solo`); verify mechanisms via CPU or synthetic rehearsals and negative controls before running GPU timings.
- **Test selection and refused-reading retry:** Check Vitest `-t` patterns against expanded `'suite > case'` names before dispatch; a refused reading on a solo window reruns once at identical settings at window end (two refusals leave the cell unread).
- **Scoped-first verification ladder:** Run fast static checks and targeted unit tests during checkpoints; run the full `steps.ts` gate battery before branch fold or release. Replace legacy `'postures'` terminology with `'lanes'`.

## State

- **Steps 1–5 (`60bd63db`, `50da0e7`, `v0.0.1`):** Closed Steps 1–4 (`learn-step1-closed`, `learn-step2-closed`, `f85c7438`, `485abdae`) and Step 5 rename/publish (`@orkestrel/infer@0.0.1` and `@orkestrel/train@0.0.1`); raw logs and closed Step 1–4 designs live at git tag `v0.0.1`.
- **Steps 6a–6c (`b66c262`, `c2e77cc`, `094c045`, `9f47385`):** Shipped `@orkestrel/test@0.0.53`–`0.0.54`, `@orkestrel/infer@0.0.2`–`0.0.3` (resting `F16` `DeltaSnapshot`, `Doeblin–Thorisson` coupling, `GraphicsEncoder`), `@orkestrel/train@0.0.2`–`0.0.3`, `@orkestrel/worker@0.0.29`, and `@orkestrel/pdf@0.0.1` (`encodePDFPages` / `renderPDFImages`).
- **Wave 0 & Release R1 (`bfca0db`, `266c33a`, `0ef7a09`, `12597d1`):** Shipped Step 7a (`#33`), Step 8a (`#34` Compact `WY`), Step 8b-1 CPU/WASM `granitemoe` (`dfb3e0b` -> `@orkestrel/infer@0.0.4`), `@orkestrel/study@0.0.34` (`#15`, `266c33a`), `@orkestrel/interpret@0.0.31` (Wave 1A `Narrator.verify` + registers, `0ef7a09`), and `@orkestrel/train@0.0.4` (`12597d1`: `#18–#21` + core `#16`).
- **Waves 1B–1C, `@orkestrel/wgsl@0.0.1`–`0.0.2`, & Release R2 (`3200702`, `266d440`, `70d57b7`, `bac857b`):** Published `@orkestrel/wgsl@0.0.1` (`3200702`), shipped Step 8c-1 (`edb6c49..730fa5a`), synthetic Step 8b-2 (`7c762d8`), `wgsl-m3` (`5c6a0bc`), and `@orkestrel/infer@0.0.5` (`70d57b7`), plus `train #13` 3D MoE adapters (`3d82c12`) and `@orkestrel/train@0.0.5` (`bac857b`). Updated `infer-pwa` (`9caf4da..4dec922`) to `@orkestrel/infer@^0.0.5`, `@orkestrel/contract@^0.0.29`, and `@orkestrel/scaffold@^0.0.155`, and `@orkestrel/wgsl` `0.0.2` (`4ee31e1..266d440`) received the fleet `contract@^0.0.29` + `scaffold@^0.0.155` release visit.
- **Realignment (`2026-12-04`, `realign-2026-12-04`):** Reconciled blind subjective and objective reassessments into `@orkestrel/wgsl` and `@orkestrel/infer` plans, `.orkestrel/debrief.md` (`D1–D115` vs `@orkestrel/scaffold@0.0.155`), and both `ROADMAP.md` files.
- **Next action:** Confirm the four realignment decisions with the user, then run `M4-probes`, `Step 8b-2 live` (`#21` + `#15`), `Step 8c-2 probe` (`#39`), and `Wave 2A` (`Step 7b-3`) in parallel while serializing GPU and Ollama runs.
