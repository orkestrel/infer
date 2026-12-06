# `@orkestrel/infer`, `@orkestrel/train`, and `@orkestrel/wgsl` Post-`0.0.5` Plan

## Goal

Complete the remaining Performance and Track A milestones across `@orkestrel/wgsl`, `@orkestrel/infer`, and `@orkestrel/train` using local paths and `swap.js --pin` tarballs (without waiting on npm publish or pushing ahead of `@orkestrel/scaffold`): closed Phase `0a` (`@orkestrel/wgsl@0.0.4`, local `b886c46`), Phase `0b` (`M4` + `#21` + `#15`, local `39823ba`), Phases `1a`–`3` (`@orkestrel/wgsl@0.0.5` `58bfd6d`, Perf Waves 1–2, `#29 (3d)`, local `3f6cb00`), and Phase `4` (`Wave 2A`: `FinQA #6` / `tev1:0.8b #25` / live `train #16`, local `@orkestrel/train` `6f9bbcd`); now execute **Phase 5: Speed Wave 3 ("Near-Ollama-Parity")** across `@orkestrel/infer` (`3a`–`3d`) ahead of **Phase 6** (`Wave 3A` / `Wave 3B` -> `@orkestrel/train`), so subjective preference training rides on the accelerated CPU/WebGPU runtime. Under `tenets.md`'s standing campaign-folder exception, the joint post-v1 plan stays in `.orkestrel/infer/plan.md` until Track A closes.

## Exit criterion

Track A closes when every item in the following list holds:

- Phase `0a` (`@orkestrel/wgsl@0.0.4` local `b886c46`) and Phase `0b` (`M4` in `infer`, retiring `PassBindCache` and `BackwardPassBatch`, live `granite3.1-moe` `#21`, `@orkestrel/study@^0.0.35` `hashStudyBytes` `#15`, and `scaffold@^0.0.156` `SchemaMask.clear()`, local `39823ba`) are closed locally.
- Perf Wave 1 (`1a` Dawn probes, `1b` `@orkestrel/wgsl@0.0.5`, `1c` `infer` `A1`–`A5` & `#41`), Perf Wave 2 (`#42`: `2a` greedy K-unroll, `2b` GPU `BatchScheduler`, `2c` `GraphicsDrafter` / VRAM `#verify()`), and Phase `3` (`#29 (3d)` CPU bounded spin `<= 250 µs`) meet all `strict: true` `0`-ULP invariance bars and `#41` `fast` (`strict: false`) bars (`>= 99.5%` decisive Ollama agreement, `0` `tev1:0.8b` drop, `>= 1.5x` whole-token GPU speedup over block-hoisted kernels).
- Phase `5` (**Speed Wave 3**, `3a`–`3d`) closes CPU/WebGPU parity targets (`Qwen3.5-0.8B` CPU `~1.10x–1.25x` Ollama, `SmolLM2-135M` CPU `~1.33x–1.55x` Ollama, WebGPU `B = 8` `.slot` batching + `schedJsMs`, adaptive prefill coalescing) with `0`-ULP `strict: true` invariance, `>= 99.5%` decisive Ollama agreement, `0` `tev1:0.8b` drop, and blind dual `orkestrel-falsify` signoff.
- Phases `4` & `6` (`Wave 2A`: closed `6f9bbcd`; `Wave 3A` with user variant review & `Wave 3B` / `train #7`) pass their sealed evaluations and dual blind audits without moving any sealed objective reading.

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
| `4` | **`Wave 2A`** *(closed locally)* | `train` / `studies` (`Step 7b-3`: `train #6`, `infer #25`, live `train #16`) | Entry gate (`wgsl@0.0.5` + `infer` `3f6cb00`); `FinQA` 3-way disjoint (`87/22/27`, `clean` `calcParseable 0.5833`, `calcExact 0.0417`, `0` think leaks vs `base` `0.9167`, `verify` `0.535` vs `raw` `0.530` / `shuffled` `0.560` noise `p=0.644`), `3` `tev1:0.8b` reads (`eval-a` `+0.165` Qwen3.5 vs SmolLM2, `eval-b` `smollm2-head` `f1 0.9778` / `hnFpr 0` at `11.9 ms` vs `tev1` `1,379 ms`, `eval-c` `0.535` vs `0.56`), and live `executeCheckedCorrection` (`2` rounds, `wager` rejected `18/160` & `80/160` neg keep flips, `3/3` planted controls); post-restore `15/15` studies | `done` | No | Provenance, 13-word overlap, and contamination |
| `5` | **`Speed Wave 3`** *(`3a`–`3c` closed locally `2026-12-06`; `3d` optional)* | `infer` (`3a`–`3c` done, `3d` optional, `@orkestrel/wgsl@^0.0.7` `189e07f`) | `3a`–`3b` complete (`P0 -> P1`: `SmolLM2-135M q4_K_M` `90.38 -> 117.20 tok/s` `+29.7%`, `Granite 1B` `50.29 -> 58.24 tok/s` `+15.8%` / prefill `493.9 -> 325.1 ms` `-34.2%`, `Qwen3.5-0.8B` `26.26 -> 29.37 tok/s` `+11.8%`, `SmolLM2-135M q8_0` `94.26 -> 104.35 tok/s` `+10.7%`); `3c` complete & audit-closed (`(i-1)` `432 -> 54` `.slot` dispatches `3.0x`, `(i-2)` `vec4` `q80BatchTile` `-25.5%`, `(i-3)` `schedJsMs` `130.08 -> 36.14 ms` `-72.2%`, `Qwen3.5 B=8` `109.03 -> 159.22 tok/s` `+46.0%` / decode `384.58 tok/s` `1.83x`, `0`-ULP strict, `service:ollama` `14/14`, `(j)`/`(k)` dropped per stop rules, `R1`–`R3` + `3/3` `mutate.ts` kills, `guides/infer.md` `36/36`); `3d` bounded probes optional | `done` (`3a`–`3c`) | Yes (`53f81ac9`) | `strict` `0`-ULP invariance, `>= 99.5%` Ollama parity, WDDM TDR |
| `5b` | **Tri-Environment Waves `A`–`E2`** *(closed locally `2026-12-06`)* | `infer` (`src/core`, `src/browser`, `src/server`) | `A` core consolidation (`PortForward`, `ForwardWorker`, `WORKER_BOOTSTRAP`, `isForwardFault`, `collectBuffers`, `GraphicsEncoder` in `src/core`; 22 duplicated browser and server wrappers retired); `B` `CachedSource` OPFS/IDB pieces, `readHostSimd`, `KernelForward`/`DeltaMixer`/`Backbone`; `C` `Peer`/`Speculator` coordination, binary wire codecs, `chooseHost`, opt-in `'Q8_0'` `DeltaSnapshot`; `D`–`E2` blind dual audit (`F-1`..`F-8`, `#1`..`#6`), `8/8` `mutate.ts` kills, Carbon closure `VERDICT: PASS` (`10/10`) | `done` | Yes | Tri-environment parity after wrapper retirement |
| `5c` | **Wave `G`** *(closed locally `2026-12-06`)* | `infer` (CPU command ring, vision WASM SIMD, skinny-`F32` LoRA GEMM) | `G2` `Encoder` clean median `4,578 -> 2,307.94 ms` (`1.98x`, Ollama CPU `2,264 ms`); `G3` `totalGpuStepMs` `2,121.95 -> 1,770.76 ms`; `G1` `SmolLM2-135M q8_0` `123.59 tok/s` `M=1`, `B=8` `287.38 tok/s`, `Qwen3.5` `B=8` `58.77 tok/s`; `0`-ULP strict; `4/4` `mutate.js` kills; `10/10` gates; `service:ollama` `19/19` | `done` | Yes (`#744`, `#756`) | Ring fault/abort semantics and `0`-ULP vision digest |
| `6` | **`Wave 3A` & `Wave 3B`** | `studies` / `train` (`Step 10a`, `Step 10b` / `train #7`) | Local rewrite -> `Narrator.verify` probe (**user variant review**) + subjective preference (`pick`/`fit`/`judge`/`ORPO`/`SimPO`) -> local `@orkestrel/train` *(moved behind Phase 5)* | `16.0–22.5` (+human) | Yes | Preserving 100% of sealed objective scores |

## Decisions

Surviving architectural and workflow rulings across `2026-11-28` through `2026-12-06`:

- **Local tarball progression & no publish/push (`2026-12-04`):** Because `@orkestrel/scaffold` holds the publish lane, advance `@orkestrel/wgsl` -> `@orkestrel/infer` -> `@orkestrel/train` through local paths and `swap.js --pin`/`--restore` tarballs (keeping `tmp/` and active `swap.js` pins uncommitted; `--restore` before clean commits) with ZERO `npm publish` or `git push`.
- **`#39` closed `KILL` & `#41` disposition (`2026-12-04`–`2026-12-05`):** Keep `#39` closed as `KILL` at its synthetic `5e-3` single-layer bar (`0.006476` `Q4_K` in `step8c2-probe`), and close `#41`: Phase `1c` shipped the coalesced `fast`-only WebGPU kernels (`multiply.fast`, `multiply.gateFast`, `expert.fast`, `expertGate.fast`, `routeFused`) under the redefined `fast` (`strict: false`) contract, while `dot4I8Packed` (`perf-41-dp4a-probe.ts`) stopped honestly under the `< 1.5x` whole-token GPU speedup stop rule (`dp4aWithQuant`: `1.070x` dense `Q8_0` `2048x1024`, `0.855x` `3584x1024`, `1.455x` `248320x1024`, `1.043x` dense `Q4_K`, `1.498x` MoE `Q4_K`; implied whole-token GPU speedups `1.26x` on `qwen35-0.8b` and `1.18x` on `granite3.1-moe`). (`strict: true` remains `0`-ULP bit-identical.)
- **`@orkestrel/study@^0.0.35` & `SchemaMask.clear()` (`2026-12-04`):** Adopt `@orkestrel/scaffold@^0.0.156` (including `oxlint` `policy(no-misnamed-method)` `SchemaMask.reset()` -> `SchemaMask.clear()`) and `@orkestrel/study@^0.0.35` (`hashStudyBytes` across `tests/setupStudy.ts` + `tests/services/ollama/*`; `computeStudySetDigest` remains for `STUDY_*_SEALS.files`: `STUDY_AGREEMENT_SEALS`, `STUDY_SEALED_SEALS`, `STUDY_QWEN_SEALS`, `STUDY_QWEN4B_SEALS`, `STUDY_QWEN35_SEALS`).
- **`M4` stop-rule ruling (`2026-12-04`):** Verified `0` uniform slab flushes across both decode (`896`-slot slab vs `415` passes in `1` batch) and `512`-token prefill (max `18` passes/batch across `48` batches; `0% <= 5%` flush budget). `M = 1` decode improved `+14–17%` (`31.07–32.06 -> 36.44 tok/s`, `0` steady `createBuffer`), and `GraphicsBackward` improved `4.45x` (`9,330.2 -> 2,098.5 ms/step`, bit-identical losses `1.8519, 1.6505, 1.4680`, `1,027.6 MiB` peak live GPU). The `+55.7 ms` (`+9.0%`, `615.2 -> 670.9 ms`, under `750 ms` test bound) `512`-token prefill delta is non-numerical per-batch `WGSLBatch` host/queue overhead (`48` block-batches × `~1.1 ms/batch` error-scope/`onSubmittedWorkDone`/object-allocation overhead) and is explicitly deferred to Perf Wave 1 (`@orkestrel/wgsl@0.0.5` + `A4`/`A5`).
- **Two-package plan location & boundaries (`2026-12-04`):** Keep the active post-v1 plan in `.orkestrel/infer/plan.md` alongside `@orkestrel/wgsl` `.orkestrel/wgsl/plan.md`; keep `100M–1.5B` pure-TS specialization (`4B` quantized desktop inference), Chromium target, `infer-pwa` isolation, local provenance, JPEG fixtures, and `@orkestrel/pdf@0.0.1` boundaries unchanged.
- **Speed Wave 3 realignment & blind deep-round rulings (`2026-12-05`, `Claude Fable 5.2` + `Gemini 4 Carbon`):** Moved `Wave 3A`/`3B` to Phase `6` and inserted Phase `5` (`Speed Wave 3`: `3a`–`3d`) in `@orkestrel/infer`. Locked: (1) open `3a` with `P0` per-op CPU time census (`< 3%` class drops out) on clean files (`ThreadExecutor` tail-share w/ fail-closed `#fault` latch & `finally` worker drain, `KernelForward` `layer === 1` + `FRAME_SLICE_MS` `yieldTurn`, incremental `InferProvider.stream`, `Tokenizer.bytes` cache); (2) branch `M = 1` hoisted quant kernels inside existing exports (`<= 14 v128`), use plain `f32x4` `mul+add` polynomial `exp` w/ bit-exact TS twin (`strict: false`), use `pmax` + first-match SIMD peak scan for `emitQ8_KQuantize`, and `array<vec4<f32>, 256>` (never `+1` stride padding) for `q80BatchTile`; (3) kill `(f)` 4-row load-time weight repacking, `(m)` live `F16` `DeltaState`, and `(l)` static `GraphicsBackward` submit coalescing (probe dispatch census only in `3d`); defer worker command lists unless post-`3a` barriers exceed `20%`.
- **Speed Wave `3c` stop-rule drops & audit closure (`2026-12-06`):** Shipped `(i-1)` `slots`/`slotsFast` batched dispatches (`432 -> 54`), `(i-2)` `array<vec4<f32>, 256>` `q80BatchTile`, and `(i-3)` `GraphicsForward` + `BatchScheduler` JS/pool reductions (`Qwen3.5-0.8B B=8` `109.03 -> 159.22 tok/s` `+46.0%`, pure decode `384.58 tok/s` `1.83x`, `0`-ULP strict, `service:ollama` `14/14`), and dropped `(j)` Granite `Q4_K` strict routing (`fast` won `1.296 < 1.317 < 1.372 ms`, `addNorm` `0.659 ms <= 0.70 ms`) and `(k)` adaptive prefill (`+1.46 ms` vs `>= 40 ms` bar, GPU `99.04%` busy post-`U3`) under the Speed Wave 3 stop rules. Closed blind dual `orkestrel-falsify` audit (`Claude Opus 5.5` `f66b9d31`, `Gemini 4 Neon` `78b28e6f`) with `R1`–`R3` repairs and `3/3` `mutate.ts` kills (`F1`, `N1`, `N3`).
- **Tri-Environment Waves `A`–`E2` (`2026-12-06`):** Consolidated shared forward, worker, encoder, and buffer logic into `src/core` (`PortForward`, `ForwardWorker`, `GraphicsEncoder`), retiring `ThreadForward*`, `WorkerForward`, `GraphicsWorker*`, and their duplicated helpers. Skipped `F-9` on `KernelForward.advance` on purpose to preserve CPU EOS and abort semantics. Reverted the `P-spin` regression, `P-tile` (`emitFastBlockMultiply` restored to `4x4`), and streamed SHA-256, and killed the `P4` cross-layer stream permanently.
- **Wave `G` Keep ruling (`#744` & `#756`, `tmp/tri-env/wave-g-decision.md §5`):** Kept `G2` (`Encoder` CPU WASM SIMD `activate`/`bias`/`center`, `0` relaxed opcodes, identical `ImageEmbedding.digest`), `G3` (`skinnyMultiply` + `skinnyTranspose`, `G3` fast parity recalibrated to apples-to-apples `lossRel <= 1e-6` / `relL2 <= 1e-5`, strict `0`-ULP unchanged), and `G1` (`P1` fixed-arity dispatch, `P2` command ring, `copy`, `P4` `B=8` scopes; `+0.9%..+7.4%` `B=8` over Ring OFF, `-2.6%..-4.9%` `prefill128`, `55%-74%` fewer wakes).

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
| `Speed Wave 3` | `< 99.5%` decisive Ollama agreement, any `tev1:0.8b` accuracy drop, any `0`-ULP `strict: true` drift, or probe failing its quantitative bar (`P0 < 3%`, `(a) < 10%` GEMV / `< 4%` tok, `(c) < 3%`, `(i)` `vec4` `< 10%` / `.slot` `< 15%`, `(k) < 40 ms` / `> 500 ms` submit, `#40 < 1.5x`) | Revert/kill failing mechanism; keep `strict: true` untouched |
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
- **Phase 4 & Speed Wave 3 `3a`–`3c` (`2026-12-05`–`2026-12-06`):** Closed Phase `4` (`Wave 2A`: `@orkestrel/train` `6f9bbcd`, `Neon 54fa3d96`, `Carbon 9d1c3152`, `VERDICT: PASS`), adopted `@orkestrel/wgsl@^0.0.7` (`1588acb`, `189e07f`), and completed Speed Wave `3a`–`3c` locally with blind dual `orkestrel-falsify` audit closure (`Claude Opus 5.5` `f66b9d31`, `Gemini 4 Neon` `78b28e6f`, `R1`–`R3` repairs + `3/3` `mutate.ts` kills `F1`/`N1`/`N3`) and final `Document` pass (`guides/infer.md` `36/36`): CPU `P0 -> P1` (`SmolLM2-135M q4_K_M` `90.38 -> 117.20 tok/s` `+29.7%`, `Granite 1B` `50.29 -> 58.24 tok/s` `+15.8%` / prefill `493.9 -> 325.1 ms` `-34.2%`, `Qwen3.5-0.8B` `26.26 -> 29.37 tok/s` `+11.8%`, `SmolLM2-135M q8_0` `94.26 -> 104.35 tok/s` `+10.7%`), WebGPU `3c` (`Qwen3.5-0.8B B=8` `109.03 -> 159.22 tok/s` `+46.0%` / decode `384.58 tok/s` `1.83x`, `schedJsMs` `130.08 -> 36.14 ms` `-72.2%`, `service:ollama` `14/14`, `strict: true` `0`-ULP unchanged; `(j)`/`(k)` dropped per stop rules), and green gates (`2111/2111` `src:core`, `161/161` `src:server`, `447/447` `src:browser`, `200/200` `policy`, `36/36` `guides`).
- **Tri-Environment Waves `A`–`E2` & Wave `G` (`2026-12-06`):** Closed core consolidation, browser and server optimizations, and `Peer`/`Speculator` coordination with blind dual audit (`F-1`..`F-8` Carbon, `#1`..`#6` Opus 5.5), E2a/E2b repairs, `8/8` `mutate.ts` kills, and Carbon closure `VERDICT: PASS` (`10/10`). Closed Wave `G` under the `#744` & `#756` Keep ruling (`tmp/runs/wave-g-bench.json`) with blind dual audit (Carbon `PASS WITH NOTES` `0` blocking; Opus `0` code defects), `NB-1`..`NB-5` hardening + Carbon closure `VERDICT: PASS`, `4/4` `mutate.js` kills, `10/10` gates (`2503/2503` `src:core`, `193/193` `src:server`, `483/483` `src:browser`, `200/200` `policy`, `13/13` `distribution`), and `service:ollama` `19/19`.
- **Next action (`2026-12-06`):** Speed Wave `3a`–`3c`, Waves `A`–`E2`, and Wave `G` are complete and audit-closed locally; commit them on user signoff and advance to Phase `6` (`Wave 3A` & `Wave 3B`).
