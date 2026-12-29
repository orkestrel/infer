# Deterministic Offload Placement and Verified Measurements

Pure-TypeScript, zero-dependency primitives that keep exact work outside the `1.06B` model. Open deferral triggers live in [`../plan.md`](../plan.md) `## Deferrals` (`OFF-*`); cuts live in [`../kills.md`](../kills.md).

## 1. Upstream Layering Law

In the fleet DAG, `@orkestrel/interpret` sits at layer `5` (`8`-package closure including `csv`, `markdown`, `html`, `codec`, `reason`). Placing reusable text primitives in **layer `1` `@orkestrel/intake`** (`deps=[contract]`) and decision/math primitives in **layer `2` `@orkestrel/reason`** (`deps=[contract, emitter]`) lets `interpret` and every sibling share them with zero cycles. Code enters layer `0` `@orkestrel/contract` only when semantics are frozen, state-free, and compact.

## 2. Placement and Shipped Proof Ledger

| Primitive(s) | Owner (Layer) | Key Verified Result | Release Status |
| --- | --- | --- | --- |
| `computeValueDiff`, `applyValueDiff`, `computeSequenceDiff`, `truncateValue` | `contract` (`0`) | `120/120` Myers DP optimality; `NaN`/`±Infinity`/`-0`/cycle refusals; explicit `{ $omitted, $length }` JSON outlines | Live `0.0.34` |
| `ContentChunker` / `chunkBytes` (FastCDC Gear) | `codec` (`1`) | `60/60` (`100%`) survival on `32 B` prefix insert; `420.8 MB/s` pure TS | Live `0.0.22` |
| `HTMLPruner` / `pruneHTML` (CETD) | `html` (`1`) | `>= 60%` chrome cut; `100%` prose/code/list/table kept | Live `0.0.33` |
| `PatternMatcher`, `repairJSONEnvelope`, `CharHash`/`SimHash`/`BM25F`, `TextVectorizerInterface`, `StaticVectorizer` reader, `parseFormattedNumber`, `FuzzyLexicon`, `collectDiverse`, `buildBudgetPreview` | `intake` (`1`) | `5,000` UTF-8 patterns in `606.5 KB` (`70.6 µs/16 KB`); `FuzzyLexicon` `379 B/term` at `10k`; `collectDiverse` `2.15 -> 7.24` distinct facts; scalar truncation fails closed | Live `0.0.6` |
| `inferTableProfile` (deduped `parseFormattedNumber`) | `csv` (`2`) | `9` domains, strict leap-day, exact `bigint` totals, unary FD, `Subtotal`/`Grand Total` detection | Live `0.0.27` |
| `QuantileSketch` (DDSketch), `FrequencySketch` (Space-Saving) | `database` (`2`) | `3,872 B < 4 KB`, max rel err `0.7762% <= 1.0%` over `6` decades; `100%` top-`10` recall | Live `0.0.41` |
| `IntegralRaster`, `computeOtsuThreshold`, `binarizeSauvola`, `segmentRasterLayout`, `computeDifferenceHash`, `RasterHead` | `image` (`2`) | `RasterHead` `9,511/10,000` (`95.11%`, `0` diffs vs NumPy); XY-cut `< 15 ms`, `>= 95%` IoU | Live `0.0.9` |
| `ScoreCalibrator`, `DriftMonitor`, `Quantity`, `CompactHead`, `TemporalInterval`, `EvidenceMonitor`, `parseFormula`/`parseEquation`, `ConstraintSolver` | `reason` (`2`) | Conformal `0.8989` (theory `0.9010`); CUSUM `FAR = 0.035%`; exact SI rationals; `EvidenceMonitor` `type1 = 0.0150`, `13.25×` faster reject; Pratt & `AC-3`/`MRV` | Live `0.0.34` |
| Tier-0 hybrid `memory.search` + coverage-gated Tier-1 (`cov >= 0.65`) | `memory` (`4`) | `-8.1 kB` bundle reuse; `10k` claims `100%` exact/typo/numeric/fielded, `0` distractor FP, `p99 3.119 ms` Tier-0 | Feature `20c3f77` (layer `4`) |
| `FuzzyLexicon` / `parseFormattedNumber` reuse | `interpret` (`5`) | `10/10` `ScanLoad` digests bit-exact + differential golden test | Feature `19ff3f4` (layer `5`) |
| `pdfRasterToRaster` zero-copy adapter | `pdf` (`5`) | Exact `144×144` px / `288×288` pt block handoff to `@orkestrel/image` | Feature `2aab7d8` (layer `5`) |
| `CompactHead` import from `@orkestrel/reason` | `infer` (`6`) | Duplicate deleted; `GraphicsForward`, `PortForward`, TLA eviction | Rebased `3021e9b`, `e25189f` (layer `6`) |
| `buildStaticVectorizer` (`"OSV1"` builder through `widenTensor`) | `train` (`7`) | `28.77 s` build, `fitRows = min(V, 2048)`, `maxAbs` `Int8` peak `127`, `MinHashIndex`/`OverlapIndex` published `0.0.19` | Feature `88670a7` (layer `7`) |

**Ratified `TG-22` split (`2026-12-28`):** Layer `0` `@orkestrel/contract@0.0.34` owns tokenizer-free `truncateValue`; layer `1` `@orkestrel/intake@0.0.6` owns query-ranked `buildBudgetPreview`.

## 3. `StaticVectorizer` (`"OSV1"`) Real `refine2` Proof

Built directly from `refine2` `BF16` (`d4f627e8...`): `8,726,970 B` (`8.32 MiB`), SHA-256 `3ab6ac06...`, `32,000/32,000` rows at peak `127`, `buildMs = 28,767`, `loadMs = 49.94`, `runtimeBpeRequired = false`. Tested on `10,000` docs, `300` dev queries (frozen `coverageFloor = 0.65`, `w1 = 0.40`), `1,200` shuffled test queries:

| Arm | Overall `R@1` | `MRR@5` | Synonym `R@1` | Typo `R@1` | Exact / Numeric | Distractor FP | `p50 / p99` | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tier0-convex` | `0.7510` | `0.8307` | `0.2208` | `0.7833` | `1.0000 / 1.0000` | `0.0000` | `4.386 / 4.964 ms` | Baseline |
| `tier0+1-ungated` | `0.7729` | `0.8461` | `0.3458` | `0.7458` | `1.0000 / 1.0000` | `0.0000` | `5.296 / 5.889 ms` | `HOLD` (typo `-3.75 pp`) |
| `tier0+1-coverage-gated` | **`0.7750`** | **`0.8520`** | **`0.3167`** | **`0.7833`** | **`1.0000 / 1.0000`** | **`0.0000`** | **`2.731 / 5.931 ms`** | **`GO`** |

Paired McNemar vs `tier0-convex` (`coverage-gated`): overall **`+2.40 pp`** (95% CI `[+1.25, +3.65]`, `b=29/c=6`, `p = 1.17e-4`), synonym **`+9.58 pp`** (95% CI `[+5.00, +14.17]`, `p = 1.17e-4`), typo/exact/numeric/distractorFP all **`0.00 pp`** delta (`failedGates: []`).
