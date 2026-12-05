# `@orkestrel/infer`, `@orkestrel/train`, and `@orkestrel/wgsl` Post-`0.0.5` Plan

## Goal

Complete the remaining Performance and Track A milestones across `@orkestrel/wgsl`, `@orkestrel/infer`, and `@orkestrel/train` using local paths and `swap.js --pin` tarballs (without waiting on npm publish or pushing ahead of `@orkestrel/scaffold`): closed Phase `0a` (`@orkestrel/wgsl@0.0.4`, local `b886c46`) and Phase `0b` (`M4` + `#21` live `granite3.1-moe:1b-instruct-q4_K_M` + `#15` `@orkestrel/study@^0.0.35` + `@orkestrel/scaffold@^0.0.156`, local `39823ba`); now execute **Performance FIRST**: Phase `1a` Perf Wave 1 Dawn probes (`P1`–`P5`), Phase `1b` `@orkestrel/wgsl@0.0.5` (`mapAsync` overlap, `Dispatch.subgroup_size`, fast reductions, `requires`, steady-state fast path), Phase `1c` Perf Wave 1 Part A (`A1`–`A5` + `#41`, plus backward wins), Phase `2` Perf Wave 2 Part B (`#42`: `2a` greedy K-unroll, `2b` GPU `BatchScheduler` persistence, `2c` VRAM `#verify()` & `GraphicsDrafter`), and Phase `3` Track B `#29 (3d)` CPU bounded busy-spin (`<= 250 µs`); then run Phase `4` (`Wave 2A`: `FinQA #6` / `tev1:0.8b #25` / live `train #16`) and Phase `5` (`Wave 3A` / `Wave 3B` -> `@orkestrel/train`) on the accelerated runtime. Under `tenets.md`'s standing campaign-folder exception, the joint post-v1 plan stays in `.orkestrel/infer/plan.md` until Track A closes.

## Exit criterion

Track A closes when every item in the following list holds:

- Phase `0a` (`@orkestrel/wgsl@0.0.4` local `b886c46`) and Phase `0b` (`M4` in `infer`, retiring `PassBindCache` and `BackwardPassBatch`, live `granite3.1-moe` `#21`, `@orkestrel/study@^0.0.35` `hashStudyBytes` `#15`, and `scaffold@^0.0.156` `SchemaMask.clear()`, local `39823ba`) are closed locally.
- Perf Wave 1 (`1a` Dawn probes, `1b` `@orkestrel/wgsl@0.0.5`, `1c` `infer` `A1`–`A5` & `#41`), Perf Wave 2 (`#42`: `2a` greedy K-unroll, `2b` GPU `BatchScheduler`, `2c` `GraphicsDrafter` / VRAM `#verify()`), and Phase `3` (`#29 (3d)` CPU bounded spin `<= 250 µs`) meet all `strict: true` `0`-ULP invariance bars and `#41` `fast` (`strict: false`) bars (`>= 99.5%` decisive Ollama agreement, `0` `tev1:0.8b` drop, `>= 1.5x` whole-token GPU speedup over block-hoisted kernels).
- Phases `4`–`5` (`Wave 2A`: `FinQA #6`, `tev1:0.8b #25`, live `train #16`; `Wave 3A` with user variant review; `Wave 3B` / `train #7`) pass their sealed evaluations and dual blind audits without moving any sealed objective reading.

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

- **`D106` (open runtime discipline):** verify post-final-commit `steps.ts` chain completeness at every release gate (enforced on `@orkestrel/wgsl@0.0.1`, `@orkestrel/infer@0.0.5`, and `@orkestrel/train@0.0.5`). `D93` (scratch Qwen recordings), `D113` (ledger prune), and the closed Step 1–4 research directories closed on `2026-12-04` with user approval.
- **Brief stopgap:** while `@orkestrel/infer` and `@orkestrel/train` remain pinned to their current canon floor ahead of the separate fleet `@orkestrel/contract@^0.0.29` / `@orkestrel/scaffold@^0.0.155` wave (which reached `@orkestrel/wgsl` `0.0.2`), every brief explicitly carries `@orkestrel/scaffold@0.0.155` process requirements (`Checkpoint A`, single final `Document` pass, two-engine cap, explicit state-machine matrices, and zero shell file writes).

## Sequence

Closed Steps `1`–`8c-1`, `wgsl@0.0.1` (`3200702` + fleet `0.0.2` `266d440`), `interpret@0.0.31`, `study@0.0.34` (`@orkestrel/study@^0.0.35` in `infer`), `pdf@0.0.1`, `infer@0.0.5`, `train@0.0.5`, `infer-pwa` OPFS/UI updates, Phase `0a` (`@orkestrel/wgsl@0.0.4`, `b886c46`), and Phase `0b` verification (`M4` + `#21` + `#15` + `scaffold@^0.0.156`) are complete locally; remaining phases progress using local tarballs (`swap.js --pin`/`--restore`) without publishing or pushing:

| Order | Phase | Package & Roadmap | Holds | Hours | Checkpoint A | Riskiest part |
| --- | --- | --- | --- | --- | --- | --- |
| `0a` | **`wgsl 0.0.4`** *(closed locally `b886c46`)* | `wgsl` | `WGSLBatch.copy`, `WGSLBatch.clear`, `WGSLSession` `resolveOptions`, extended `trace` (`mode`, `spans`), 6 catalog exports (`0` collisions), Dawn + bench + dual audit | `done` | Yes (`19f4e4d6`) | Mid-pass copy/clear barrier and tracing overhead |
| `0b` | **`M4` + `#21` + `#15`** *(closed locally `39823ba`)* | `infer` (`#12`, `#21`, `#15`) | `GraphicsForward` + `GraphicsBackward` on `@orkestrel/wgsl@0.0.4` (`swap.js --pin`), retire `PassBindCache` & `BackwardPassBatch`, live `granite3.1-moe` (`10/10`), `scaffold@^0.0.156` (`SchemaMask.clear()`), `guides/infer.md` (`36/36`), `@orkestrel/study@^0.0.35` (`hashStudyBytes`), `Opus 5.5` + `Neon` `APPROVE` | `done` | Yes | `GraphicsBackward` parity & `512-tok` prefill wait deferral (`A4`/`A5`) |
| `1a` | **`Perf probes`** *(done `2026-12-04`)* | `infer` / `wgsl` | Solo Dawn probes (`P1`–`P5`): `Dispatch.subgroup_size` compiles uniformly (`P1`), `dot4I8Packed` works without `requires` (`P2`), double-buffered `mapAsync` `0.175 ms` vs `3.05 ms` (`P3`), block-hoisted `3.33x–3.45x` (`P4`), `48`-submit `M4` prefill breakdown (`P5`) | `done` | No | Dawn D3D12 `mapAsync` overlap & Tint uniformity behavior |
| `1b` | **`wgsl 0.0.5`** *(closed locally `58bfd6d`)* | `wgsl` | `WGSLBatch.flush()`, parallel `mapAsync` overlap, `Dispatch.subgroup_size`, 4-way subgroup folds, `test:bench` `1.1451x`, `test:service:dawn` `53/62`, `Opus 5.5` + `Neon` `APPROVE`, pinned into `infer` (`swap.js --pin`) | `done` | Yes | Multi-frame readback synchronization and subgroup portability |
| `1c` | **`Perf Wave 1 (Part A)`** *(closed locally `2026-12-05`)* | `infer` (`#41`, `A1`–`A5`) | Strict-safe block-hoisted GEMV + direct `subgroupAdd`, `#41` coalesced `fast` kernels (`dot4I8Packed` stopped `< 1.5x`), `addNorm`/`ropeCache`/`deltaPrep`/`deltaGateNorm`/`routeFused`/`expertGate` fusion, single-pass decode + overlapped `mapAsync`, `.slot` GPU-resident `BatchScheduler` (`87.47 tok/s` `Qwen3.5`, `87.63 tok/s` `B=8`) | `done` | Yes (`eb38659b`) | `fast` (`strict: false`) `>= 99.5%` Ollama parity + `0` `tev1` drop |
| `2` | **`Perf Wave 2 (Part B)`** *(closed locally `2026-12-05`)* | `infer` (`#42`: `2a`, `2b`, `2c`) | `2a` `ADVANCE_COUNT = 4` greedy `advance()` unroll (`96.11–100.34 tok/s` `Qwen3.5`, `188.38 tok/s` `SmolLM2-135M`, `90.75 tok/s` `Granite MoE` `fast`, `32/32` `select(1)` match); `2b` `BatchSpan.selection` GPU `select` (`99.67 tok/s` `B=8` `Qwen3.5`); `2c` VRAM `#deltaSnapshotBuffer` `verify`/`restore` + `GraphicsDrafter` (`64/64` greedy bit-identical on real `draft.gguf`) | `done` | Yes (`a139856b`) | Multi-token delta/KV rollback parity under `#verify()` |
| `3` | **`Track B #29 (3d)`** *(closed locally `2026-12-05`)* | `infer` | CPU WASM bounded busy-spin (`THREAD_SPIN_MS = 0.25`) in `KERNEL_PROGRAM` + `ThreadExecutor.#settle`, per-worker `wakeSlot` dispatch, adaptive `workers` sizing (`<= 8` batch), `DeltaMixer` shared-worker prefill (`SmolLM2-135M` `71.76 tok/s`, `1.89x–2.06x` Ollama; `B=8` `157.02 tok/s`; `Qwen3.5` `372.6 ms` judge p50) | `done` | Yes (`a139856b`) | Cross-core contention & adaptive busy-spin cutoff |
| `4` | **`Wave 2A`** *(local path)* | `train` / `studies` (`Step 7b-3`: `train #6`, `infer #25`, live `train #16`) | Entry gate: pin local Phase 0b–3 `@orkestrel/infer` + `@orkestrel/wgsl@0.0.5` build into `@orkestrel/train`; run `FinQA` 5-stage outside-data pipeline, 3 `tev1:0.8b` sealed reads (`advance(4)` `~96–100` `fast` / `41.9 tok/s` `strict`, judge `p50 ~373 ms`), and live `executeCheckedCorrection` (`~2.1 s/step` `Finetuner`) | `8.5–11.0` | No | Provenance, 13-word overlap, and contamination |
| `5` | **`Wave 3A` & `Wave 3B`** | `studies` / `train` (`Step 10a`, `Step 10b` / `train #7`) | Local rewrite -> `Narrator.verify` probe (**user variant review**) + subjective preference (`pick`/`fit`/`judge`/`ORPO`/`SimPO`) -> local `@orkestrel/train` | `16.0–22.5` (+human) | Yes | Preserving 100% of sealed objective scores |

## Decisions

Surviving architectural and workflow rulings across `2026-11-28` through `2026-12-04`:

- **Local tarball progression & no publish/push (`2026-12-04`):** Because `@orkestrel/scaffold` holds the publish lane, advance `@orkestrel/wgsl` -> `@orkestrel/infer` -> `@orkestrel/train` through local paths and `swap.js --pin`/`--restore` tarballs (keeping `tmp/` and active `swap.js` pins uncommitted; `--restore` before clean commits) with ZERO `npm publish` or `git push`.
- **`#39` closed `KILL` & `#41` disposition (`2026-12-04`–`2026-12-05`):** Keep `#39` closed as `KILL` at its synthetic `5e-3` single-layer bar (`0.006476` `Q4_K` in `step8c2-probe`), and close `#41`: Phase `1c` shipped the coalesced `fast`-only WebGPU kernels (`multiply.fast`, `multiply.gateFast`, `expert.fast`, `expertGate.fast`, `routeFused`) under the redefined `fast` (`strict: false`) contract, while `dot4I8Packed` (`perf-41-dp4a-probe.ts`) stopped honestly under the `< 1.5x` whole-token GPU speedup stop rule (`dp4aWithQuant`: `1.070x` dense `Q8_0` `2048x1024`, `0.855x` `3584x1024`, `1.455x` `248320x1024`, `1.043x` dense `Q4_K`, `1.498x` MoE `Q4_K`; implied whole-token GPU speedups `1.26x` on `qwen35-0.8b` and `1.18x` on `granite3.1-moe`). (`strict: true` remains `0`-ULP bit-identical.)
- **`@orkestrel/study@^0.0.35` & `SchemaMask.clear()` (`2026-12-04`):** Adopt `@orkestrel/scaffold@^0.0.156` (including `oxlint` `policy(no-misnamed-method)` `SchemaMask.reset()` -> `SchemaMask.clear()`) and `@orkestrel/study@^0.0.35` (`hashStudyBytes` across `tests/setupStudy.ts` + `tests/services/ollama/*`; `computeStudySetDigest` remains for `STUDY_*_SEALS.files`: `STUDY_AGREEMENT_SEALS`, `STUDY_SEALED_SEALS`, `STUDY_QWEN_SEALS`, `STUDY_QWEN4B_SEALS`, `STUDY_QWEN35_SEALS`).
- **`M4` stop-rule ruling (`2026-12-04`):** Verified `0` uniform slab flushes across both decode (`896`-slot slab vs `415` passes in `1` batch) and `512`-token prefill (max `18` passes/batch across `48` batches; `0% <= 5%` flush budget). `M = 1` decode improved `+14–17%` (`31.07–32.06 -> 36.44 tok/s`, `0` steady `createBuffer`), and `GraphicsBackward` improved `4.45x` (`9,330.2 -> 2,098.5 ms/step`, bit-identical losses `1.8519, 1.6505, 1.4680`, `1,027.6 MiB` peak live GPU). The `+55.7 ms` (`+9.0%`, `615.2 -> 670.9 ms`, under `750 ms` test bound) `512`-token prefill delta is non-numerical per-batch `WGSLBatch` host/queue overhead (`48` block-batches × `~1.1 ms/batch` error-scope/`onSubmittedWorkDone`/object-allocation overhead) and is explicitly deferred to Perf Wave 1 (`@orkestrel/wgsl@0.0.5` + `A4`/`A5`).
- **Two-package plan location & boundaries (`2026-12-04`):** Keep the active post-v1 plan in `.orkestrel/infer/plan.md` alongside `@orkestrel/wgsl` `.orkestrel/wgsl/plan.md`; keep `100M–1.5B` pure-TS specialization (`4B` quantized desktop inference), Chromium target, `infer-pwa` isolation, local provenance, JPEG fixtures, and `@orkestrel/pdf@0.0.1` boundaries unchanged.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Sealed digests | Any moved sealed digest (`0.0.1` or `0.0.5`) or backward loss drift stops the unit | None; the change is wrong |
| Template | The admitted feature list (`guides/infer.md` § Chat templates) | An adopted model template uses a refused feature |
| Agreement | One repair round on `#21` live `granitemoe`, then a design question | A planted control passes |
| Numerics | Decisive disagreement against Ollama or TypeScript reference (`guides/infer.md`) | Non-decisive margins are reported, never stops |
| `M4` speed & flushes | Settled `2026-12-04`: `0` slab flushes (`<= 5%`), decode `36.44 tok/s` (`+14–17%`), backward `2,098.5 ms` (`4.45x`); `+55.7 ms` `512`-tok prefill delta (`670.9 ms < 750 ms` bar) deferred to Perf Wave 1 `A4`/`A5` | Perf Wave 1 `A4`/`A5` |
| `Perf Wave 1 (#41)` | `< 99.5%` decisive Ollama agreement, any `tev1:0.8b` accuracy drop, or `< 1.5x` whole-token GPU speedup over block-hoisted kernels | Revert `fast`-only kernel variant; `strict: true` stays untouched |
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
| Track B `#29` runtime speed limits (`SmolLM2-135M`, `4B` GPU, `M_knee = 32`, Varentropy `k >= 4`) | Explicitly reopened after Track A functional completion (`(3d)` closed `2026-12-05`) | `@orkestrel/infer` |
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
| `#39` synthetic `5e-3` single-layer `dot4I8Packed` bar | `step8c2-probe` ran `3.18x–3.66x` faster on GPU but hit `maxLogitDiff = 0.006476` on `Q4_K` vs synthetic `5e-3`; superseded by `#41` on sealed Ollama agreement + `tev1:0.8b` |
| `2026-12-02` `math-physics-frontiers.md` cuts | Head-wide `U_256` Hadamard KV (`P1` crest inflation), Riemannian `ScaledGD` LoRA (`AdamW` won `3.3x`), Kahan 2-`BF16` third overlay, and `Muon` on `<10M` micro-models (`13.9x` worse than `AdamW`) |

`guides/infer.md` § Deferred and limits and `@orkestrel/train` `guides/train.md` § Deferred and limits hold runtime limits and triggers.

## Practices

Project-specific rules beside `@orkestrel/scaffold@0.0.155` (`AGENTS.md`, `.agents/orchestration.md`, `.claude/rules/*`, `.agents/skills/*`):

- **Design cap & checkpoints:** Stop after `*/types.ts` edits at **Checkpoint A** (`npm run check`, `scaffold surface` `0` collisions, non-author ratification) before implementation edits. Run one single final `Document` pass after implementation converges (zero wording findings during implementation audits). Keep independent audits strictly within the two-engine cap (`orchestration.md`).
- **State machines (`orkestrel-matrix`):** Express multi-flag lifecycles as explicit discriminated single-word unions backed by Markdown transition matrices under `tests/fixtures/matrices/`.
- **Serialized GPU and Ollama runs:** Serialize all WebGPU timing and live Ollama runs across checkouts and worktrees (`lane.ts --solo`); verify mechanisms through CPU or synthetic rehearsals and negative controls before running GPU timings.
- **Test selection and refused-reading retry:** Check Vitest `-t` patterns against expanded `'suite > case'` names before dispatch; a refused reading on a solo window reruns once at identical settings at window end (two refusals leave the cell unread).
- **Scoped-first verification ladder:** Run fast static checks and targeted unit tests during checkpoints; run the full `steps.ts` gate battery before branch fold or release. Replace legacy `'postures'` terminology with `'lanes'`.

## State

- **Steps 1–5 (`60bd63db`, `50da0e7`, `v0.0.1`):** Closed Steps 1–4 (`learn-step1-closed`, `learn-step2-closed`, `f85c7438`, `485abdae`) and Step 5 rename/publish (`@orkestrel/infer@0.0.1` and `@orkestrel/train@0.0.1`); raw logs and closed Step 1–4 designs live at git tag `v0.0.1`.
- **Steps 6a–6c (`b66c262`, `c2e77cc`, `094c045`, `9f47385`):** Shipped `@orkestrel/test@0.0.53`–`0.0.54`, `@orkestrel/infer@0.0.2`–`0.0.3` (resting `F16` `DeltaSnapshot`, `Doeblin–Thorisson` coupling, `GraphicsEncoder`), `@orkestrel/train@0.0.2`–`0.0.3`, `@orkestrel/worker@0.0.29`, and `@orkestrel/pdf@0.0.1` (`encodePDFPages` / `renderPDFImages`).
- **Wave 0 & Release R1 (`bfca0db`, `266c33a`, `0ef7a09`, `12597d1`):** Shipped Step 7a (`#33`), Step 8a (`#34` Compact `WY`), Step 8b-1 CPU/WASM `granitemoe` (`dfb3e0b` -> `@orkestrel/infer@0.0.4`), `@orkestrel/study@0.0.34` (`#15`, `266c33a`), `@orkestrel/interpret@0.0.31` (Wave 1A `Narrator.verify` + registers, `0ef7a09`), and `@orkestrel/train@0.0.4` (`12597d1`: `#18–#21` + core `#16`).
- **Waves 1B–1C, `@orkestrel/wgsl@0.0.1`–`0.0.2`, & Release R2 (`3200702`, `266d440`, `70d57b7`, `bac857b`):** Published `@orkestrel/wgsl@0.0.1` (`3200702`), shipped Step 8c-1 (`edb6c49..730fa5a`), synthetic Step 8b-2 (`7c762d8`), `wgsl-m3` (`5c6a0bc`), and `@orkestrel/infer@0.0.5` (`70d57b7`), plus `train #13` 3D MoE adapters (`3d82c12`) and `@orkestrel/train@0.0.5` (`bac857b`). Updated `infer-pwa` (`9caf4da..4dec922`) to `@orkestrel/infer@^0.0.5`, `@orkestrel/contract@^0.0.29`, and `@orkestrel/scaffold@^0.0.155`, and `@orkestrel/wgsl` `0.0.2` (`4ee31e1..266d440`) received the fleet `contract@^0.0.29` + `scaffold@^0.0.155` release visit.
- **Realignment (`2026-12-04`, `realign-2026-12-04`):** Reconciled blind subjective and objective reassessments into `@orkestrel/wgsl` and `@orkestrel/infer` plans, `.orkestrel/debrief.md` (`D1–D115` vs `@orkestrel/scaffold@0.0.155`), and both `ROADMAP.md` files.
- **Next action & post-`Wave 2A` Track B order:** Execute Phase `4` (`Wave 2A`: pin local accelerated `@orkestrel/infer` + `@orkestrel/wgsl@0.0.5` into `@orkestrel/train`, then run `FinQA #6`, `tev1:0.8b #25`, live `train #16`), then advance to Phase `5` (`Wave 3A` / `Wave 3B`); pull remaining domain-triggered `infer` runtime work behind `Wave 2A`/`3A–3B` in priority order: (1) WebGPU `B >= 4` `loadActTile` bank-conflict + `recur.slot` batching, (2) `FORWARD_CHUNK` prefill coalescing + MoE `tile32` (`#40`), and (3) `GraphicsBackward` multi-layer submit batching.
