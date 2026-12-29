# `@orkestrel/infer` Campaign Plan

Active plan for the `flagship` (`1.06B` `refine2` + `set2` adapters), deterministic offload across layers `0`–`5`, `@orkestrel/cortex`, `hearth`, and the Option A `60`-package release wave. Earlier plans and retrospectives (`2026-12-02` to `2026-12-26`) remain in git at tag `archive-wave4-2026-12-28`.

## Goal and Exit Bar

Deliver a pure-TypeScript local inference stack running the frozen `1.06B` `refine2` trunk plus `5` uniform `r=8` contract adapters (`tabular`, `reason`, `claims`, `turn`, `module`) inside `@orkestrel/cortex` and single-tab Chromium `hearth` (`<= 1,316.00 MiB` tab + VRAM, `0` sealed looks breached, `>= 95.00%` `Q4_K_M` match, `4`-part McNemar gate passed, `0` `guard`-suite regressions), backed by deterministic offload packages published in layers `0`–`8`.

## State (`2026-12-28`)

- **Flagship trunk (`refine2`).** Frozen `BF16` master (`d4f627e8...`, `2.12 GB`, Merge #1 off `cooldown`, Merge #3 across `refine0 -> refine1 -> refine2`; `add_bos_token=true`, `bos_token_id=32766`) quantized locally to `Q4_K_M` (`06eb2921...`, `647 MB`) and `Q8_0` (`2f10866f...`, `1.13 GB`). Both passed `11/11` `hearth` integrity checks (`2,862 ms` / `4,669 ms` load).
- **Adapter set (`refine2/set2`).** Five uniform `r=8` adapters (`11,404` rows, `0` eval overlap) finished training and Colab eval (`r2.1-adapters-1b-receipt.json`, `2026-12-28T23:52:06Z`, `10/10` orthogonality, `5/5` SHA-256 verified, L4 disconnected at `0.00 CU/hr`, `2,125.21 CU` left). On `panel-d-240`: `claim-set` `100%`, `prose-control` `100%`, `reason-plan` `83.33%`, `turn-step` `75.42%`, `tabular` `74.58%` (`module` local `tsc`/parity eval pending).
- **Offload (`StaticVectorizer` `"OSV1"`).** `static-vectorizer-r2-32k.bin` (`8.32 MiB`, `3ab6ac06...`, zero runtime BPE) proved `GO` on real `refine2` (`+2.40 pp` overall, `+9.58 pp` synonym, `p = 1.17e-4`, `0` regressions, `p99 5.931 ms`).
- **Release wave (`../release.md`).** Option A layers `0`–`3` (`38/60`) are published, confirmed (`served=true`), and pushed (`@orkestrel/contract@0.0.34`, `12/12` layer `1`, `15/15` layer `2` on OTP `371899`, `10/10` layer `3` on OTP `720372`). Layer `4` (`9` packages) is preparing in parallel.
- **Storage & seals.** Drive `Orkestrel/` and local `OrkestrelData/` (`2,007 === 2,007` files, `seals/` untouched, zero deletions) mirrored 1-to-1; `reclaim-preview.json` awaits user sign-off (`309.325 GB` reclaim + `55.866 GB` optional feeds). `0 / 2` `v3` sealed looks consumed, `\$0.00` Runpod spend, `archive-wave4-2026-12-28` tagged locally.
- **Next action.** Finish layer `4`–`8` publishes (`22/60` left), score `module` locally + reconcile `process-480` schema mismatch, restamp `set2` onto `Q4_K_M`/`Q8_0`, and apply pure-TS `cortex`/`hearth` cleanups (`ENG-01`).

## Sequence

Ordered post-restart execution sequence (every `PROMOTE` row in `## Deferrals` maps here):

1. **Close `set2` local proof and align private apps (`ENG-01`).** Download and SHA-256-verify `set2`, disconnect Colab L4 (`0.00 CU/hr`), mirror Drive `Orkestrel/` and local `OrkestrelData/` 1-to-1, restamp `set2` onto `Q4_K_M`/`Q8_0`, and apply pure-TS `-ing`, hyphen, and manifest cleanups in `@orkestrel/cortex` and `hearth` (updating `HEARTH_DEFAULT_MANIFEST` from `refine1` to `refine2/set2` and adding `contract: CortexContractId` plus schema/`HeadRecord` digest pins).
2. **Resume Option A release wave (layers `3`–`8`, `32/60`).** Run `wave.js --plan` to confirm layer counts, publish layer `3` through layer `8` (`infer@0.0.31`, `train@0.0.20`, `study@0.0.49`, `foundry@0.0.10`), run `scaffold catalog --all`, sweep trailing `devDependencies`, sync private `cortex` and `hearth`, and verify `W-BARREL` (`59/59`) across visited packages (`ENG-13`).
3. **Engine, host, and library hardening wave.**
   - `@orkestrel/infer@0.0.32`: `computeStudySetDigest` dedup (`ENG-02`, `#15`), `4` conformance flags to `21/21` (`ENG-04`), `SchemaMask.#stepObject` probe and `compileSchemaGrammar` typed refusals (`ENG-05`), `BackboneOptions.prefixes` `slots > 1` guard and dead `buildPassAdapter` removal (`ENG-06`), plus one host-keyed `0.0.31.json` bottleneck snapshot (`ENG-07`).
   - `hearth`: re-measure `pair8k` `WS+VRAM <= 1,316.00 MiB` (`ENG-03`, cap to `4` hot slots with LRU eviction on miss and isolate post-swap `+38.19 MiB` jump), then run `journey` (`240` turns) and `soak` (`30` minutes) (`ENG-14`).
   - `@orkestrel/pdf`: failing-first real-PDF whitespace rival fixture (`ENG-08`).
   - `@orkestrel/study`: cluster bootstrap CIs (`row.group`) and `beforeAll` backbone-load dedup (`ENG-09`).
   - `@orkestrel/interpret`: failing-first tests for `detail: 'line'` factor retention and `'Rule Two'` number-word parsing (`ENG-10`).
   - `@orkestrel/template`: `{{ 1e400 }}` non-finite parity test (`ENG-11`, `#28`).
   - `@orkestrel/database`: `HyperLogLog` decision probe against exact `Set` on lake distinct counts (`OFF-09`).
4. **Holdout population and sealed `v3` evaluation (`DATA-01`).** Populate `G2`, `G4`, `G5`, and `ledger-c` holdout manifests (excluding `mdn/content` `CC-BY-SA`), run the `Rung-1` blinded keyed guard to `pass`, freeze the shipped stack, and run sealed `v3` looks (`Look 1/2`).
5. **Next model horizon (post-`v3`).** Scope `compact500m` distillation from `refine2`, lockstep `/v2` wire-contract cleanup (`designs/lineage.md`), and evaluate optional `refine3` (`8K` context) if `8K` retrieval is required by a live workflow.

## Active Decisions

| Date | Decision | Record |
| --- | --- | --- |
| `2026-12-28` | Freeze `refine2` trunk (`d4f627e8...`), kill `strict-ts-off`, ship Hybrid `orkestrel.module-plan/v1` plus `AnswerMask` direct-TS fallback on `5` uniform `r=8` adapters | [`research/models.md`](research/models.md) |
| `2026-12-28` | Freeze `/v1` wire strings baked into `set2` weights with TSDoc mirror citations; move to `/v2` in lockstep at `set3` or `refine3` | [`designs/lineage.md`](designs/lineage.md) |
| `2026-12-28` | Ratify `TG-22` L0/L1 split (`contract@0.0.34` `truncateValue`; `intake@0.0.6` `buildBudgetPreview`) | [`research/offload.md`](research/offload.md) |
| `2026-12-28` | Separate Runpod/`<= 64M` scratch kill (`[#kill-rented-gpu]`) from authorized Colab `flagship` compute; enforce blind two-engine review | [`tenets.md`](tenets.md) |
| `2026-12-28` | Kill-Bar Policy: kill strictly true fails or strictly superseded items; never kill net-positive zero-regression near-misses | [`tenets.md`](tenets.md) |
| `2026-12-27` | Ban `-ing` words in declared names except approved nouns and cited external mirrors; park `363M` for `compact500m` | [`tenets.md`](tenets.md) |

## Governing Skills

| Unit Kind | Skill |
| --- | --- |
| Package hardening, Checkpoint A, centralization | `orkestrel-harden` |
| Release waves, visits, OTP publish, closeout | `orkestrel-publish` |
| State-transition matrices | `orkestrel-matrix` |
| Bounded async concurrency models | `orkestrel-tla` |
| Blind skeptical audit rounds | `orkestrel-falsify` |
| Browser journeys and resolved-style checks | `orkestrel-journey` |
| Campaign retrospective and retention | `orkestrel-debrief` |

## Deferrals

| Id | Subject | Opened | Trigger | Reviewed | Disposition | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `ENG-01` | Close `set2` local proof, Drive mirror, `cortex` and `hearth` pure-TS `-ing`/hyphen/manifest cleanups | 2026-12-28 | Scheduled in Sequence 1 | 2026-12-28 | PROMOTE | `5/5` `DONE.json` on Drive; `hearth` still pinned to `refine1` `ae35d9e0...` |
| `ENG-02` | `infer #15` `computeStudySetDigest` dedup against `@orkestrel/study/server` | 2026-12-28 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | `@orkestrel/study/src/server/helpers.ts` already exports `computeStudySetDigest` |
| `ENG-03` | `pair8k` `WS+VRAM <= 1,316.00 MiB` residency cap and `+38.19 MiB` swap jump probe | 2026-12-28 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | `proof-1b-post-unitb-report.md` read `1,318.73 MiB` with `5` packs |
| `ENG-04` | `4` `false` conformance flags (`missingBaseRefused`, `wrongBaseRefused`, `clearEmptiesAndMatchesBase`, `retiredWeightsFreed`) | 2026-12-28 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | `17/21` `true` baseline; `wrongBaseRefused` gates `hearth` migration |
| `ENG-05` | `SchemaMask.#stepObject` multi-space probe and `compileSchemaGrammar` typed refusals | 2026-12-28 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | Unhandled `pattern`, `format`, `multipleOf`, `allOf`, `$ref` risk guard drift |
| `ENG-06` | `BackboneOptions.prefixes` `slots > 1` guard and dead `buildPassAdapter` removal | 2026-12-26 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | Non-strict `slots > 1` snapshot mismatch documented; `helpers.ts:30059` dead |
| `ENG-07` | Host-keyed `0.0.31.json` bottleneck snapshot (`max(5%, 2 * spread)`) | 2026-12-28 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | Last snapshot stopped at `0.0.7.json`; backfill killed |
| `ENG-08` | `W-RIVAL-WS` real-PDF whitespace rival fixture (`@orkestrel/pdf`) | 2026-12-12 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | Reached `count=2`; third hold refused by `campaign.md` |
| `ENG-09` | `D-STUDY-15` cluster bootstrap CIs (`row.group`) and `D97` `beforeAll` dedup | 2026-12-12 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | Reached `count=2`; required by `row.group` fold rule |
| `ENG-10` | `@orkestrel/interpret` `detail: 'line'` factor drop and `'Rule Two'` tests | 2026-12-28 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | Surfaced in archived `neurosymbolic.md` § 9C; verify on `0.0.59` |
| `ENG-11` | `infer #28` `@orkestrel/template` `isTemplateExpression` `{{ 1e400 }}` parity | 2026-12-07 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | Live check `2026-12-28` confirmed `isFiniteNumber` still called |
| `ENG-12` | `@orkestrel/agent` `## Recollections` `messages[1]` KV tail invalidation and `#carry` | 2026-12-27 | `@orkestrel/agent@0.0.70` opens a prefix-preserving tail slot | 2026-12-28 | HOLD (count=1) | `cortex` sorts recollections to stabilize until upstream release |
| `ENG-13` | `W-BARREL` `59/59` barrel and interface check across visited Option A packages | 2026-12-10 | Scheduled in Sequence 2 | 2026-12-28 | PROMOTE | Runs inside each remaining layer `3`–`8` visit |
| `ENG-14` | `journey` (`240` turns) and `soak` (`30` minutes) browser suite (`Panel F`) | 2026-12-21 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | Required before sealed `v3` `Look 1/2` |
| `ENG-15` | `infer #13` `joinBytes`, `#14` `SHA256_PATTERN`, `#37` `ByteSourceInterface` | 2026-12-02 | `@orkestrel/codec@0.0.23` and `@orkestrel/contract@0.0.35` published | 2026-12-28 | HOLD (count=1) | Live check `2026-12-28` confirmed owners lack shared exports; register `SURFACE_TRANSFERS` |
| `ENG-16` | `W-SEMVER` `0.1.0` graduation wave and `reason` pre-`0.1.0` triage | 2026-12-09 | Option A wave reaches `60/60` published | 2026-12-28 | HOLD (count=1) | Wait for wave closeout before starting `0.1.0` |
| `ENG-17` | `W-QUANTS`, `W-TOOLBOX`, `W-BATCH-EVAL` (`BatchScheduler` eval `<= 2048`) | 2026-12-12 | First drafted pre-registration projects `>= 120 h` serial eval or names missing quant | 2026-12-28 | HOLD (count=1) | No active pre-registration exceeds `120 h` |
| `ENG-18` | `infer #35` `U_32` `'Q4_0'` KV and `W-CTX-DECOUPLE` `deep 16K–64K` | 2026-12-12 | A trunk passes the `8K` needle test and exceeds `Q8_0` KV budget | 2026-12-28 | HOLD (count=1) | `refine2` reads `F/F` at `8K` (`maxSeqLen: 2048` clip) |
| `DATA-01` | Populate `G2`/`G4`/`G5`/`ledger-c` holdouts and run `Rung-1` blinded keyed guard | 2026-12-21 | Scheduled in Sequence 4 | 2026-12-28 | PROMOTE | `v31-holdout-registry.json` shows `0` entries; guard reads `not-run` |
| `DATA-02` | `compact500m` prune and distill from frozen `refine2` | 2026-12-27 | `refine2/set2` passes `gate` and `hearth` `live` probe | 2026-12-28 | HOLD (count=1) | Supersedes parked `363M` |
| `DATA-03` | `refine3` trunk refresh at `maxSeqLen: 8192` | 2026-12-28 | A live `cortex` or `hearth` workflow requires `8K` retrieval past `refine2` `4K` | 2026-12-28 | HOLD (count=1) | `refine2` clipped `1,076` rows at `maxSeqLen: 2048` |
| `DATA-04` | `<think>` A/B experiment (`2,400` staged rows) | 2026-12-27 | `refine3` SFT brief opens or `set2` misses `< 85%` on a planning slice | 2026-12-28 | HOLD (count=1) | Non-thinking `set2` baseline finishes first |
| `DATA-05` | Foundry `F-3..F-4`, `K-2..K-4`, `D130` `createHTTPSource`, Parquet | 2026-12-14 | First `v8` or `compact500m` multi-GiB lake build brief opens | 2026-12-28 | HOLD (count=1) | `@orkestrel/foundry@0.0.10` sits at layer `8` |
| `DATA-06` | `kiln` gaps `G1`/`G2`/`G5`/`G6`, `ChunkedLoss` flag, data bugs `D1–D4`/`D7` | 2026-12-25 | First weighted SFT or `compact500m` distill run brief opens | 2026-12-28 | HOLD (count=1) | Unweighted `set2` run unaffected |
| `DATA-07` | `Funnel` / `FunnelJudge` (`@orkestrel/agent`) and `workflow`/`program` adapters | 2026-12-16 | `>= 0.75` AUROC gate reads pass and layer `4` `workflow`/`program` publish | 2026-12-28 | HOLD (count=1) | Held behind `set2` `5`-adapter closure |
| `OFF-03` | `XorFilter` (`Xor8` peeling fuse filter, `codec`) | 2026-12-28 | Consumer holds `>= 100,000` static keys where JS `Set` exceeds `4 MiB` | 2026-12-28 | HOLD (count=1) | Probe verified `0` FN, `9.84 bits/key`, `48.8 ns/k` |
| `OFF-07` | Write-time model alias expansion (`3..5` aliases on `memory` write) | 2026-12-28 | Independent synonym suite compares against `StaticVectorizer` `"OSV1"` baseline | 2026-12-28 | HOLD (count=1) | Unmeasured hypothesis beside proven `StaticVectorizer` |
| `OFF-08` | `RaBitQ` 1-bit asymmetric quantization (`intake`/`memory`) | 2026-12-28 | Live index exceeds `250,000` vectors and `Int8` rescore `p99 > 10 ms` | 2026-12-28 | HOLD (count=1) | `10k` claims run at `2.64 MB`, `p99 3.771 ms` |
| `OFF-09` | `HyperLogLog` distinct-count probe vs exact `Set` (`database`) | 2026-12-27 | Scheduled in Sequence 3 | 2026-12-28 | PROMOTE | Reached `count=2`; decision probe produces pass or `KILL` reading |
| `OFF-24` | `scanApproximateSpans` / `locateQuote` Myers anchor (`intake`) | 2026-12-28 | First `cortex`/`agent`/`pdf` quote-anchor call site opens | 2026-12-28 | HOLD (count=1) | Myers kernel shipped in `@orkestrel/intake@0.0.6` |
| `OFF-26` | `computeLinearAssignment` Jonker-Volgenant (`reason`) | 2026-12-28 | First `csv`/`table`/`pdf`/`cortex` alignment caller replaces greedy matching | 2026-12-28 | HOLD (count=1) | `~140 LOC`, `< 15 µs` at `32×32` |
| `OFF-27` | `DisjointSet` + `scanGraphComponents` Tarjan SCC (`reason`/`contract`) | 2026-12-28 | Second package beside `reason` names a cycle or cluster call site | 2026-12-28 | HOLD (count=1) | `reason` ships `findNegativeCycles` only |
| `OFF-28` | `verifyTotal` half-unit printed-decimal interval checks (`reason`) | 2026-12-28 | `Quantity` exposes decimal scale and `interpret`/`csv` names a rounding check | 2026-12-28 | HOLD (count=1) | `~120 LOC` exact interval arithmetic |
| `OFF-29` | `fitRobustTrend` (Theil-Sen) + `flagOutliers` (MAD fence, `reason`) | 2026-12-28 | `Narrator` template or `HygieneScorer` names an offline trend summary | 2026-12-28 | HOLD (count=1) | `~150 LOC` resilient to single outliers |
| `OFF-30` | Hybrid `encodeEliasFano` + `LEB128` cold postings codec (`codec`) | 2026-12-28 | Persisted SQLite or IndexedDB `memory` postings exceed `10 MiB` | 2026-12-28 | HOLD (count=1) | `0.595 B/posting` at `df=20k`, `0` parity mismatches |
| `OFF-31` | `Block-Max WAND` early-termination top-k (`memory`) | 2026-12-28 | Live `memory` exceeds `250,000` docs and exhaustive `BM25F` `p99 > 10 ms` | 2026-12-28 | HOLD (count=1) | `10k` claims run at `p99 3.119 ms` |
| `OFF-32` | `OverlapIndex` min-hash window thinning (`train`) | 2026-12-28 | `foundry` `OverlapIndex` resident heap exceeds `256 MiB` | 2026-12-28 | HOLD (count=1) | Held as `40`-LOC option inside `OverlapIndex` |
| `OFF-33` | `AffineRange` correlated uncertainty propagation (`reason`) | 2026-12-28 | `OFF-28` ships and a fixture shows naive interval inflation | 2026-12-28 | HOLD (count=1) | Deferred behind exact `verifyTotal` |
| `OFF-34` | Split `@orkestrel/intake` into a second layer-`1` package | 2026-12-28 | One tree-shaken import exceeds `10 KB` min+gzip or needs async I/O | 2026-12-28 | HOLD (count=1) | Guards against bloat across growing dependents |

## Stable Anchors

- Permanent rented-GPU and local-scratch cut: <a id="kill-rented-gpu"></a>[`kills.md#kill-rented-gpu`](kills.md#kill-rented-gpu) (preserves legacy `plan.md:237` reference; Runpod stays `\$0.00`, Colab `flagship` runs authorized in [`tenets.md`](tenets.md)).
