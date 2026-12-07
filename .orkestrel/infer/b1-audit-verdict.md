# Track B Wave B1 Reconciled Audit Verdict

Audited across `@orkestrel/infer` (`HEAD = b46510f`), `@orkestrel/train` (`HEAD = 69bd3a5`), and `infer-pwa` (`HEAD = 175ffe9`), excluding `@orkestrel/interpret` and peer-owned files (`infer/.orkestrel/infer/research/neurosymbolic.md` and peer files under `train`).

## Engines and Coverage

- **Neon (`research`):** Audited all seven claims (`Claim 0` through `Claim 6`) across all three checkouts (`75/75` citations resolved through `cite.js`): `VERDICT: CONFIRMED`.
- **Claude Opus 5.5 (`opus` through `claude-cli`):** Audited `infer`, `train`, and `infer-pwa`, plus targeted closure re-checks after remediation on `infer` `F1` (`14/14` citations resolved, `VERDICT: PASS`) and `infer-pwa` Claim 0 + Claim 3 fixes (`VERDICT: PASS`).

## Initial Findings Remediated Before Closure

1. **Claim 3 (`infer` WebGPU factories and `owned` surface):** Moved `owned?: boolean` off `GraphicsShaderOptions` / `GraphicsDeviceOptions` / `GraphicsForwardInput` / `GraphicsBackwardInput` / `WorkerForwardOptions` onto the four `Graphics*Options` constructor interfaces only; migrated `createGraphicsEncoder`, `createGraphicsForward`, `createGraphicsBackward`, and `createGraphicsDrafter` in `src/core/factories.ts` to strict `resolveOptions` validation; updated test helpers (`pickGraphicsForwardInput`, `pickWorkerForwardOptions`) and added explicit negative assertions in `tests/src/core/factories.test.ts`; tightened all 12 `signal` field predicates in `src/core/factories.ts` and `src/server/factories.ts` to `isTimeoutSignal`.
2. **Outside finding `F-OUT-1` (`BatchScheduler.#admitWaiting` admission fault isolation):** Guarded `next.mask.clear()` through `BatchScheduler.#clearMaskSafe` (`src/core/schedulers/BatchScheduler.ts`) so a throwing `MaskInterface.clear()` rejects the queued caller and continues admitting subsequent requests; covered in `tests/src/core/schedulers/BatchScheduler.test.ts`.
3. **Claim 2 (`TB-11e.1` linear KMP stop matching):** Upgraded `buildCompletion` (`src/core/helpers.ts`) to linear KMP matching and added precomputed `InferProvider.#stopTables` with `#buildStopTable`, `#matchStop`, and `#holdback` (`src/core/providers/InferProvider.ts`), eliminating per-chunk `Int32Array` allocations; added overlapping-prefix tests in `tests/src/core/helpers.test.ts` and `tests/src/core/providers/InferProvider.test.ts`.
4. **Claim 6 (`D120` WebGPU pass coverage):** Updated `buildCustomMultiplyCase` to repack `Q8_0` weights through `repackQ8_0Run`, added non-multiple-of-8 `rows = 12` tests for `multiply.{F32,BF16,Q8_0,Q4_K,Q6_K}.{fast,gateFast}` in `tests/src/browser/passes/integration.test.ts`, and pre-filled `runMoEFastPass` output slices with a `7.5` sentinel (`tests/setupBrowser.ts`) so out-of-range zero writes cannot pass vacuously.
5. **Claim 0 & Claim 3 (`infer-pwa` option and validator hardening):** Mapped `startApplicationServer` contract faults through `optionFaultToError` to `INVALID_HOST`, `INVALID_PORT`, and `INVALID_OPTIONS`, refused whitespace `root`, and consolidated `parseServerPort` inside `compute` (`infer-pwa/app/server/handlers.ts`); aligned `BrowserOptions.storage`, `BrowserSession.#storage`, and `isStorage` on `Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>` so `createStorage({ reads: false })` never triggers `.length` getters during construction (`infer-pwa/app/browser/types.ts`, `BrowserSession.ts`, `validators.ts`); enforced the `<= 2_147_483_647` `setTimeout` bound on `isStallBudget` and `ModelSession.budget` with matching tests.

## Final Claim Rulings

- **Claim 0 (Contract conformance):** `CONFIRMED` (`npx @orkestrel/scaffold surface` reports `0` recorded collisions, `0` closed collisions; advisory "MaskInterface" beside "TaskInterface" from `workflow` (edit distance 1) ruled kept under `@orkestrel/infer` per `.claude/rules/names.md` § Fleet name ownership (disjoint contracts: token-logit constraint state machine vs observable workflow leaf entity; 0 other fleet guides claim a `*Mask*` surface export; `@orkestrel/infer` owns the `Mask*` family); `train` Wave B1 added zero public exports).
- **Claim 1 (Gap G1 mask relocation, bounded LRU cache, admission isolation, `free` fast path):** `CONFIRMED`.
- **Claim 2 (`TB-11e.1` linear KMP stop matcher and precomputed provider tables):** `CONFIRMED`.
- **Claim 3 (Strict `@orkestrel/contract` migration, `isTimeoutSignal`, and `owned` default):** `CONFIRMED` across Wave B1 changes in `infer`, `train` (`tests/setupOllama.ts` `createLoopback`, `tests/studies/records.test.ts`), and `infer-pwa`.
- **Claim 4 (`D116` `src:server` contention timeout removal):** `CONFIRMED` (verified through full `vite.config.ts` and `tests/src/server/factories.test.ts` diff).
- **Claim 5 (`TB-11a` & `#41` WGSL uniformity, bounds, and `strict: true` isolation):** `CONFIRMED`.
- **Claim 6 (`D120` non-vacuous WebGPU pass tests):** `CONFIRMED`.

## Pre-Existing Deferred Follow-Ups and Accepted Thresholds

- `infer` pre-existing `F2`: `WorkerForwardOptions` (`src/browser/factories.ts`) and `ThreadForwardOptions` (`src/server/factories.ts`) inherit `pager?: ExpertPagerInterface` from `ForwardOptions` without forwarding it into worker setup; `PortForward` (`src/core/forwards/PortForward.ts:170`) uses `optionalOption(instanceOf(AbortSignal))`. Left untouched as pre-existing outside Wave B1 scope.
- `train` pre-existing Wave B0 follow-ups identified by Opus static scan: `TrainerCSVColumns`, `FlipIndexes`, `adapter: optionalOption(isRecord)`, `createTrainQueue` passthrough, and `tests/setupOllama.ts` pre-existing `startIsolatedOllama` helpers. Left untouched as pre-existing outside Wave B1 scope.
- CPU `BatchScheduler B=8` benchmark (`tests/services/ollama/performance.test.ts`): measured `194.53 tok/s` vs improved isolated CPU baseline `111.14 tok/s` (`1.82x` ratio vs `1.85` floor, `tokensMatch: true`), accepted by user without altering `performance.test.ts`.
