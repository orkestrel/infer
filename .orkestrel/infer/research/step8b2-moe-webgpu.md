# Track A Wave 1 MoE Reconciled Design (`@orkestrel/train` `#13` & `@orkestrel/infer` Step `8b-2` / `#21`)

> **Status note (2026-12-07):** Closed historical design — `train #13` (`0.0.5`), `infer #21` live Granite parity (Phase `0b`), `M4` `@orkestrel/wgsl@^0.0.7` migration (retiring `PassBindCache` and `BackwardPassBatch`), and `expertBucket` MoE `tile32` (`Wave A`) all landed by `0.0.7`. Open Track B notes: PEFT/Safetensors 3D MoE export (`UNSUPPORTED`), unrouted-expert `adamw` decoupled weight decay, and gathered expert-major `tile32` prefill GEMM.

Reconciled from blind Fable 5.2 (subjective lane) and Gemini 4 Carbon (objective lane) rounds against `infer` `730fa5a` (`Step 8c-1`) and `train` `12597d1` (`0.0.4`).

---

## 1. Cross-Repo Boundary & Axis Ordering Invariant

- `@orkestrel/train` (`0.0.4`) already pins `@orkestrel/infer@^0.0.4`, which exports Step `8b-1` 3D types (`AdapterPair.experts`, `SectionEntry.experts`, `TrainAdapterSlot.experts`, `TrainSectionSlot.experts`, `ExpertFeedLayout`, `encodeCompactTensor(..., experts)`).
- Unit A (`@orkestrel/train` `#13`) and Unit B (`@orkestrel/infer` Step `8b-2` / `#21`) touch strictly disjoint trees (`package.json` stays untouched in both repos during Wave 1).
- **Axis invariant:** GGUF on disk stores `[columns, rows, experts]`; runtime `ParameterState.shape` stores `[experts, rows, columns]` (expert-major flat `Float32Array`, slice `e` at offset `e * rows * columns`).

---

## 2. Unit A — `@orkestrel/train` (`ROADMAP.md` `#13`)

- **`src/core/types.ts`:** Extend `CheckpointTarget` with `readonly experts?: number` (omitted for 1D/2D targets, positive integer for 3D expert stacks).
- **`src/core/validators.ts`:** Update `isCheckpointTarget` to permit `'experts'`, enforce `Object.hasOwn(value, 'experts')` positive safe-integer validation (`>= 1`), and verify `parameters`, `first`, and `second` each equal `(experts ?? 1) * rows * columns`.
- **`src/core/constants.ts`:** Leave `PEFT_TARGET_SPECS` and `SECTION_SAFETENSORS_SPECS` scoped to `['llama', 'qwen35']`; add explicit `UNSUPPORTED` refusal (`checkPEFTFamily`) naming GGUF as the supported route for `'granitemoe'` / 3D adapters.
- **`src/core/helpers.ts` & `src/core/finetuners/Finetuner.ts`:**
  - Add `stateToTarget`, `targetToState`, optional `expert?: number` parameter on `addLoRAStrip`, and `checkPEFTFamily`.
  - Update `buildCheckpointGGUF`, `readCheckpointGGUF`, `stepCheckpointAdam`, `buildAdapterGGUF`, `buildSectionGGUF`, `mergeGGUF`, `combineAdapters`, and `checkAdapterArchitecture` (`!ARCHITECTURE_FAMILIES[family].interleaved` instead of `family === 'llama'`) to propagate and index optional `experts`.
  - Verify natively 3D-compatible modules (`diffWeights`, `traceSections`, `countFlips`, `calibrateAdapter`, `SerialFitter`, `ThreadFitter`, `FileCheckpointStore`, `IndexedDBCheckpointStore`) with targeted 3D test cases.

---

## 3. Unit B — `@orkestrel/infer` (`Step 8b-2` / `ROADMAP.md` `#21`)

### Hard Invariants
1. **Zero dense WGSL string changes (`0` ULP guarantee):** Never alter existing `EMBED_PART`, `PASS_SOURCES.add`, or `BACKWARD_PASS_SOURCES.scatterEmb` strings. Route `ArchitectureScales` (`embedding`, `residual`, `logit`) through a new `'factor'` pass (`PASS_PROGRAMS`), and pass optional `scale?: number` (default `1 / Math.sqrt(width)`) into `buildAttendPass` (`GraphicsForward` + `GraphicsBackward`).
2. **Mandatory FTZ Subnormal Guard:** Every MoE WGSL shader reading or writing integer `routes`, `counts`, `lists`, or `ledger` MUST bind `Buffer 0` (`state`) as `var<storage, read_write> state: array<u32>` and convert floats via `bitcast<f32>` / `bitcast<u32>`.
3. **`PassBindCache`, `BackwardPassBatch`, `KernelForward`, `KernelBackward` stay unchanged** (`@orkestrel/wgsl` `M4` folds graphics classes later). Keep `GraphicsForward` and `GraphicsBackward` DOM-free in `src/core` with borrowed `GPUDevice` ownership.
4. **Gated optimization deferral:** Keep per-item indexed MoE execution for `8b-2`; defer gathered expert-major `tile32` GEMM to a future ROADMAP row unless measured backward throughput triggers it.

### Locked Contracts
- **`src/core/constants.ts`:**
  - `PASS_PROGRAMS` gains `'route'`, `'expert'`, `'mixture'`, `'factor'`.
  - Add `STACKED_TARGETS = Object.freeze(['ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps'] as const)`, `EXPERT_PARTS`, `EXPERT_SOURCES` (`Record<WeightFormat, string>`), `PASS_SOURCES` (`route`, `mixture`, `factor`), and `BACKWARD_PASS_SOURCES` (`mixtureBwd`).
- **`src/core/types.ts`:**
  - Export `StackedTarget = (typeof STACKED_TARGETS)[number]` and `ExpertLedger { fault: boolean; predicted: readonly (readonly number[])[]; routed: readonly (readonly number[])[] }`.
  - Extend `ExpertScratchLayout` with BOTH `readonly weights: number` (dedicated non-aliasing normalized top-`k` routing weights) AND `readonly ledger: number` (fault word + predicted/routed expert masks).
  - Add `readonly pager?: ExpertPagerInterface` to `ForwardOptions` and `GraphicsForwardOptions`.
  - Add `readonly experts?: number` to `GraphicsTrainSlot`, `GraphicsAdapterSlot`, and `GraphicsOverlaySlot`.
  - Extend `GraphicsWorkLayout` with `readonly experts?: { routes, weights, lists, counts, scores, gated, product, output, gradients: { weights, output, product, gated, scores } }`.
- **`src/core/validators.ts`:** Add `isStackedTarget`, validate optional `pager` on `ForwardOptions` / `GraphicsForwardOptions`, and validate `experts` via `Object.hasOwn(..., 'experts')` positive safe-integer guard on `GraphicsTrainSlot` / `GraphicsAdapterSlot` / `GraphicsOverlaySlot`.
- **`src/core/helpers.ts`, `GraphicsForward.ts`, `GraphicsBackward.ts`:**
  - Replace hardcoded `GraphicsForward` / `GraphicsBackward` `UNSUPPORTED` constructor throws on `architecture.moe` / non-default `scales`.
  - Size `GraphicsForward` uniform slab dynamically from warm plan pass count (`>= layers * 36 + 32`).
  - Repack `Q8_0` 3D expert slices per expert in `buildPassWeights` (maintaining 4-byte code alignment), keep `computeMemoryLength` / `computeMemoryLayout` synced for `weights` + `ledger`, lift `#configureAdapter` 3D handling in `GraphicsBackward`, and implement owner-form zero-atomics `mixtureBwd` with explicit gradient zeroing on `accumulate == 0` so unrouted experts stay `0` while `adamw` updates all `E` experts.
