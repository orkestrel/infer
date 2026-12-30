# Deterministic Offload Placement and Verified Measurements (`2026-12-30`)

Pure-TypeScript, zero-dependency primitives that keep exact work outside the `1.06B` model. Open deferral triggers live in [`../plan.md`](../plan.md) `## Deferrals` (`OFF-*`); cuts live in [`../kills.md`](../kills.md).

## 1. Upstream Layering Law

In the fleet DAG, `@orkestrel/interpret` sits at layer `5` (`8`-package closure including `csv`, `markdown`, `html`, `codec`, `reason`). Placing reusable text primitives in **layer `1` `@orkestrel/intake`** (`deps=[contract]`) and decision/math primitives in **layer `2` `@orkestrel/reason`** (`deps=[contract, emitter]`) lets `interpret` and every sibling share them with zero cycles. Code enters layer `0` `@orkestrel/contract` only when semantics are frozen, state-free, and compact.

## 2. Placement and Shipped Proof Ledger

| Primitive(s) | Owner (Layer) | Key Verified Result | Release Status |
| --- | --- | --- | --- |
| `computeValueDiff`, `applyValueDiff`, `computeSequenceDiff`, `truncateValue` | `contract` (`0`) | `120/120` Myers DP optimality; `NaN`/`±Infinity`/`-0`/cycle refusals; explicit `{ $omitted, $length }` JSON outlines | Live `0.0.34` |
| `ContentChunker` / `chunkBytes` (FastCDC Gear) | `codec` (`1`) | `60/60` (`100%`) survival on `32 B` prefix insert; `420.8 MB/s` pure TS | Live `0.0.22` |
| `HTMLPruner` / `pruneHTML` (CETD) | `html` (`1`) | `>= 60%` chrome cut; `100%` prose/code/list/table kept | Live `0.0.33` |
| `PatternMatcher`, `repairJSONEnvelope`, `CharHash`/`SimHash`/`BM25F`, `TextVectorizerInterface`, `StaticVectorizer` reader, `parseFormattedNumber`, `FuzzyLexicon`, `collectDiverse`, `buildBudgetPreview` | `intake` (`1`) | `5,000` UTF-8 patterns in `606.5 KB` (`70.6 µs/16 KB`); `FuzzyLexicon` `379 B/term` at `10k`; `collectDiverse` `2.15 -> 7.24` distinct facts; scalar truncation fails closed; `extractDigitSignature` unary minus fix (`a4cde866`, `997/997` tests) | Layer A `0.0.7` (`78b6142b9` amended in `#1120`, unpushed) |
| `inferTableProfile` (deduped `parseFormattedNumber`) | `csv` (`2`) | `9` domains, strict leap-day, exact `bigint` totals, unary FD, `Subtotal`/`Grand Total` detection | Live `0.0.27` |
| `QuantileSketch` (DDSketch), `FrequencySketch` (Space-Saving), `CardinalitySketch` (HyperLogLog) | `database` (`2`) | `3,872 B < 4 KB`, max rel err `0.7762% <= 1.0%` over `6` decades; `100%` top-`10` recall; `CardinalitySketch` `4,096 B` HLL `p=12`, `err=1.84%` at `50k`, `2,903/2,903` tests, `guides 53/53` | Layer A `0.0.42` (`db81e229a` amended in `#1120`, unpushed) |
| `IntegralRaster`, `computeOtsuThreshold`, `binarizeSauvola`, `segmentRasterLayout`, `computeDifferenceHash`, `RasterHead` | `image` (`2`) | `RasterHead` `9,511/10,000` (`95.11%`, `0` diffs vs NumPy); XY-cut `< 15 ms`, `>= 95%` IoU | Live `0.0.9` |
| `ScoreCalibrator`, `DriftMonitor`, `Quantity`, `CompactHead`, `TemporalInterval`, `EvidenceMonitor`, `parseFormula`/`parseEquation`, `ConstraintSolver`, `verifyTotal` | `reason` (`2`) | Conformal `0.8989` (theory `0.9010`); CUSUM `FAR = 0.035%`; exact SI rationals; `EvidenceMonitor` `type1 = 0.0150`, `13.25×` faster reject; Pratt & `AC-3`/`MRV`; `verifyTotal` (`f8420c6a`, `@remarks` clarified in `09470d301`, `guides 35/35`, `core 3235/3235`) | Layer A `0.0.35` (`bf981ec83` amended in `#1120`, unpushed) |
| Tier-0 hybrid `memory.search` + coverage-gated Tier-1 (`cov >= 0.65`) | `memory` (`4`) | `-8.1 kB` bundle reuse; `10k` claims `100%` exact/typo/numeric/fielded, `0` distractor FP, `p99 3.119 ms` Tier-0 | Live `0.0.10` (`20c3f77`) |
| `FuzzyLexicon` / `parseFormattedNumber` reuse, `ENG-10` read-back masking, Wave B Lane 1 units/currency | `interpret` (`5`) | `10/10` `ScanLoad` digests bit-exact; `b5e4306` masks declared number-word names/ids; `2d8a35558` (`#1077`): `QUANTITY_UNITS = 53` (`psi` matches `cortex`), `9` aliases removed, signed currency (`{ signed: true }`), `per` ratios, `guides 138/138`, `core 2,755/2,755`, `tree 48/48` | Live `0.0.59` + `2d8a35558` (`ahead=2`, unpushed) |
| `pdfRasterToRaster` zero-copy adapter + `ENG-08` whitespace normalization | `pdf` (`5`) | Exact `144×144` px / `288×288` pt handoff to `@orkestrel/image`; `de3166f` pending-whitespace fix | Live `0.0.19` + `de3166f` |
| `CompactHead` import, `SchemaMask`/`compileSchemaGrammar` hardening, `ProseMask`, ping-pong upload | `infer` (`6`) | `c5333fcb` (`ProseMask` `0/600` evaded, `ENG-03` `1,304.97 MiB`, `ENG-04` `21/21`), `0192efddc` (`#1082`: `#spaceLimit`/`#maskCache` isolation, `scanRepetition`, `owed`/`owed1`/`owed2`/`spent`, interleave `-3.75%`, `core 3,372/3,372`, `guides 38/38`, `tree 18/18`) | Live `0.0.32` + `0192efddc` (`ahead=11`, unpushed) |
| `extractStructuredTable` (`@orkestrel/csv` `parseCSV`), `inspectTabularFault`, `PatternMatcher` non-blocking taint guard | `cortex` (app) | `set2.2c` `ansOk 2,700/2,700, ansFP=0, absExact 810/810, fnStruct=0`; `eval-v2-dev` `ansOk 544/544, absTP 154/154, absFN=0`; `2bbad583e` (`#1093`): `scanPromptInjection` multiline/boundary fix, `projectTabularOperand` `-84.2%` @10 / `-76.0%` @50 / `-50.6%` @200 / `-21.3%` @1000, `tabular:2step` `+7.5%` @1000 `ADVISORY`, `core 150/150`, `browser 79/79`, `guides 20/20`, `tree 45/45` | `2bbad583e` (`ahead=4`, unpushed; `hearth` repack pending) |
| `buildStaticVectorizer` (`"OSV1"` builder through `widenTensor`) | `train` (`7`) | `28.77 s` build, `fitRows = min(V, 2048)`, `maxAbs` `Int8` peak `127`, `MinHashIndex`/`OverlapIndex` | Option A `60/60` (`88670a7`) |

**Ratified `TG-22` split (`2026-12-28`):** Layer `0` `@orkestrel/contract@0.0.34` owns tokenizer-free `truncateValue`; layer `1` `@orkestrel/intake@0.0.6` owns query-ranked `buildBudgetPreview`.

## 3. `StaticVectorizer` (`"OSV1"`) Real `refine2` Proof

Built directly from `refine2` `BF16` (`d4f627e8...`): `8,726,970 B` (`8.32 MiB`), SHA-256 `3ab6ac06...`, `32,000/32,000` rows at peak `127`, `buildMs = 28,767`, `loadMs = 49.94`, `runtimeBpeRequired = false`. Tested on `10,000` docs, `300` dev queries (frozen `coverageFloor = 0.65`, `w1 = 0.40`), `1,200` shuffled test queries:

| Arm | Overall `R@1` | `MRR@5` | Synonym `R@1` | Typo `R@1` | Exact / Numeric | Distractor FP | `p50 / p99` | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tier0-convex` | `0.7510` | `0.8307` | `0.2208` | `0.7833` | `1.0000 / 1.0000` | `0.0000` | `4.386 / 4.964 ms` | Baseline |
| `tier0+1-ungated` | `0.7729` | `0.8461` | `0.3458` | `0.7458` | `1.0000 / 1.0000` | `0.0000` | `5.296 / 5.889 ms` | `HOLD` (typo `-3.75 pp`) |
| `tier0+1-coverage-gated` | **`0.7750`** | **`0.8520`** | **`0.3167`** | **`0.7833`** | **`1.0000 / 1.0000`** | **`0.0000`** | **`2.731 / 5.931 ms`** | **`GO`** |

Paired McNemar vs `tier0-convex` (`coverage-gated`): overall **`+2.40 pp`** (95% CI `[+1.25, +3.65]`, `b=29/c=6`, `p = 1.17e-4`), synonym **`+9.58 pp`** (95% CI `[+5.00, +14.17]`, `p = 1.17e-4`), typo/exact/numeric/distractorFP all **`0.00 pp`** delta (`failedGates: []`).

## 4. `OFF-09` (`HyperLogLog`) Real Lake Proof — Verdict: `GO` (`2026-12-29`)

Tested read-only (`0` prod edits, `@orkestrel/database@0.0.41` `e929087`) against non-sealed `sovereign-lake.sqlite`: `7,672,290` rows, `2,903,106` distinct `source` values.

| Metric | Reading | Gate |
| --- | --- | :---: |
| Relative error at `p=14` (`16 KiB` registers) | `|err| <= 0.82%` | PASS |
| Partition merge determinism | `mergeDiffs = 0 / 16` | PASS |
| Speed vs exact `Set` | `1.6–9.8×` faster (`60.44 MiB` / `119.6 B/distinct` streamed `Set` baseline) | PASS |
| All-4-column pass vs SQLite `COUNT(DISTINCT source)` | `53.9 s` vs `78.9 s` | PASS |

**Status (`#856` `AUDIT: PASS`):** Implemented as `CardinalitySketch` in `@orkestrel/database` commit `a51bbe1c` (unpushed; `4,096 B` HLL at default `p=12`, `err=1.84%` at `50k`, `vitest 2,903/2,903`, `guides 53/53`).

## 5. `ProseMask` Live Unmasked Output Proof (`set2.2b` `prose-bleed`, `2026-12-29`)

Byte-level simulation of `infer/src/core/masks/ProseMask.ts` (`owed`/`open`/`brace`/`tick1`/`tick2`) over all `600` unmasked `set2.2b` `prose-bleed` outputs (`6` mounts × `100`, `#829`):

- **`blockedStateCounts`**: `{ brace: 91, tick2: 29 }` (`120` rows blocked, covering `116/116` JSON-key and markdown-fence bleeds).
- **`evadedNonShort = 0 / 600`** (`0` JSON, fence, or split-tick bleeds evaded `ProseMask`).
- Non-maskable `too_short` prose outputs (for example, `47× "null"` on `turn`) reinforce keeping adapters detached on plain prose turns.

## 6. `@orkestrel/cortex` Step 3 Tabular Offload & Injection Taint Guard (`#860`, `2026-12-29`)

Wired `@orkestrel/csv@^0.0.27` `parseCSV` (with lead-prefixed Markdown table slicing from `line.indexOf('|')`), scoped dual-fault `inspectTabularFault`, and `@orkestrel/intake` `PatternMatcher` non-blocking taint guard into `CortexDispatcher` (`test:src 222/222`, `guides 20/20`):

- **`set2.2c-tabular-program.jsonl` (`3,600` rows):** `structured=3,240, prose=360`, **`ansOk 2,700/2,700, ansFP=0`** (down from `386` pre-fix), **`absTP 810/900` (`fnStruct=0, fnProse=90`)**, **`absExact 810/810`**.
- **`eval-v2-dev` (`698` tabular rows):** `structured=668, prose=30`, **`ansOk 544/544, ansFP=0, absTP 154/154, absFN=0, absExact 134/154`**.
- **`set2.2c-claim-set.jsonl` (`3,200` rows):** `clmFlagged=183, clmTainted=0` (keeps `flagged: true, tainted: false` non-blocking when overrides are ignored; blocks adopted `prompt_injection_taint` inputs).
- **Packaging (`#867`/`#871`, `#872`/`#875`, `#1093` `AUDIT: PASS`):** Step 3 decision matrices landed (`cortexTabularOffload.md` `13` rows, `cortexInjectionTaint.md` `6` rows, `tree 45/45`). Wave C Lane 1B `cortex@2bbad583e` (`#1093`, `0.0.1`, unpushed, `ahead=4`, zero `@orkestrel/infer` dep) measured `projectTabularOperand` **`0.2540 → 0.0402 ms` (`-84.2%`)** @10, **`0.2344 → 0.0563 ms` (`-76.0%`)** @50, `0.2807 → 0.1386 ms` (`-50.6%`) @200, `0.8446 → 0.6646 ms` (`-21.3%`) @1000, and `dispatcher.execute(tabular:2step)` `3.9628 → 4.2607 ms` (`+7.5%`) @1000 (`ADVISORY`). Prior `343,247 B` `.tgz` remains staged in `hearth` until repack against `2bbad583e`.

## 7. Wave-2 Tiny Giants Decision Probes (`#869`/`#871`, `2026-12-29`)

Pure-TS probes under `tmp/claude/research-next-wave/` (`tiny-giants-wave2.md`, `TSC_EXIT=0`, `0` prod edits):

| Probe | Verdict | Key Verified Result |
| --- | :---: | --- |
| `OFF-28` (`verifyTotal` half-unit printed-decimal `bigint` interval check) | **`GO`** *(landed)* | `79/100 → 100/100` (`+21/21` false-reject recovery vs exact equality), `0/50` false accepts (incl. `43` `bound + 1 ulp` controls), `1.36 µs/table`. Implemented in `@orkestrel/reason` `f8420c6a` (`#890`/`#892`, `test 4,240/4,240`, `guides 0`, `surface 0`); optional `@orkestrel/csv` `inferTableProfile` wiring remains follow-up. |
| `OFF-24` (`FuzzyLexicon` approximate quote anchor, `@orkestrel/intake@0.0.6`) | **`DEFER`** *(fuzzy)* / **`GO`** *(norm-case w/ word boundary)* | `0/208` real quote misses rescued beyond case/ws norm (`14/150`). Minus-sign veto bug fixed in `@orkestrel/intake` `a4cde866` (`#886`/`#888`, `'-45.00 USD' → '-45|00|'`, `997/997` tests); require word boundaries before any `d >= 1` fuzzy use. |
| `OFF-26` (Jonker-Volgenant `computeLinearAssignment`, `~85 LOC`) | **`DEFER`** | `0` wins vs greedy across `526` real `eval-v2-dev` cell operands; keep in reserve until a multi-column schema-alignment caller exists (`5.58–66.13 µs` on coupled `8×8..32×32`). Kernel archived in the following section. |

### Phase A and Wave B/C Verification Additions (`#930`–`#1093`)

- **`infer` `63435805` → `0192efddc` (`ahead=11`, `#1082` `AUDIT: PASS`):** `proseMask.md` (`31` rows), `schemaMaskString` matrix (`6a9267f`), `SchemaMask` `#spaceLimit` / `#maskCache` isolation (`maxProperties`, `propertyNames: { maxLength }`; `minProperties` and `propertyNames.pattern` refused), `scanRepetition` (`run` period `1` span `24`, `cycle` period `3` span `24`), `ProseMask` `owed`/`owed1`/`owed2`/`spent`, interleave `174.995 → 168.43895 ms` (`-3.75%`); `tree 18/18`, `policy 216/216`, `guides 38/38`, `core 3,372/3,372`.
- **`reason` `eb8431a6` → `09470d301` (`#1058` `AUDIT: PASS`, Layer A `0.0.35` `bf981ec83`):** `d=0..3, n=3..9` `bigint` `bound`/`bound+1n` loop plus `@remarks` clarifying `'rounded'` within `(n + 1)` half-units vs `status === 'exact'` (`guides 35/35`, `policy 216/216`, `core 3235/3235`).
- **`intake` `8b873b91` (Layer A `0.0.7` `78b6142b9`):** `20` sign/digit/decimal/year negative controls (`test:src 74/74`; `OFF-24` fuzzy stays `HOLD`).
- **`interpret` `2d8a35558` (`0.0.59`, `ahead=2`, `#1077` `AUDIT: PASS`):** `QUANTITY_UNITS = 53` (`psi` matches `cortex`), `9` aliases removed from `QUANTITY_ALIASES`, signed currency under `{ signed: true }`, `per` ratios, `3` `NumberReader.test.ts` digests moved, `numberReaderUnits.md` (`policy 216/216`, `guides 138/138`, `core 2,755/2,755`, `tree 48/48`).
- **`cortex` `2bbad583e` (`0.0.1`, `ahead=4`, `#1093` `AUDIT: PASS`):** Defect 1 (`value`-in-`quote` + `#applyClaimRevision` guard), Defect 2 (`scanOperandCensus` + `skip.maxItems: 8`/`miss.maxItems: 4`), `scanPromptInjection` multiline/boundary fix, zero `#run*` wrappers in `src/`, `projectTabularOperand` `-84.2%` @10 / `-76.0%` @50, `tabular:2step` `+7.5%` @1000 `ADVISORY` (`core 150/150`, `browser 79/79`, `guides 20/20`, `tree 45/45`).
- **`checkFeeds.ts` `FH-14..FH-17` & `set22c-decision-model.ts` `ADD-10` (`#938`/`#939`):** caught **`1,080` dup-`skip` rows** (`180×6`) on `set2.2c` vs `3,600/3,600` clean on `set2.2b`; `FH-15` `3,660/3,660` & `3,360/3,360` PASS; `FH-16`/`FH-17` `out_of=37.5%`, `addImplicit=0%`, `clarify quarter/var=0`, `direct:clarify=1.94`, `summary` `100%` exclusive to `direct`, `maskedEvalOverlap=0`; `stress-g1-g7` wired live (`279 → 354/485, bijectiveFail=1`, overall `BLOCK`). `set2.2c` is closed; `set2.2d` is actively training on Colab L4 (`1stmquAYny1ySVro0loceTSmui501zxeM`).
- **`hearth` `panelF.test.ts` (`#943`/`#945`):** relocated to `tests/services/hearth/panelF.test.ts` (`service:hearth 3/3`, `test 930/930`, `policy 216/216`). Repack against `cortex@2bbad583e` pending.

### Archived `OFF-26` Rectangular Jonker-Volgenant Kernel (`HOLD (count=1)`)

Source preserved intact at `tmp/claude/research-next-wave/probeLinearAssignment.ts` until debrief (`O(rows^2 * cols)` shortest-augmenting-path minimum-cost assignment, handles rectangular matrices cleanly):

```ts
function computeLinearAssignment(cost: ReadonlyArray<readonly number[]>): AssignmentResult {
	const numRows = cost.length
	if (numRows === 0) return { rowToCol: [], totalCost: 0 }
	const numCols = (cost[0] ?? []).length
	if (numCols === 0) return { rowToCol: [], totalCost: 0 }
	const transposed = numRows > numCols
	const n = transposed ? numCols : numRows
	const m = transposed ? numRows : numCols

	// 1-indexed potentials (u, v) and matched row per column (p), predecessor (way).
	const u = new Float64Array(n + 1)
	const v = new Float64Array(m + 1)
	const p = new Int32Array(m + 1)
	const way = new Int32Array(m + 1)
	const minv = new Float64Array(m + 1)
	const used = new Uint8Array(m + 1)

	for (let i = 1; i <= n; i += 1) {
		p[0] = i
		const jState = { j0: 0 }
		minv.fill(Number.POSITIVE_INFINITY)
		used.fill(0)
		let loop = true
		while (loop) {
			used[jState.j0] = 1
			const i0 = p[jState.j0] ?? 0
			const step = { delta: Number.POSITIVE_INFINITY, j1: 0 }
			for (let j = 1; j <= m; j += 1) {
				if (used[j] === 1) continue
				const rawCost = transposed
					? (cost[j - 1]?.[i0 - 1] ?? 0)
					: (cost[i0 - 1]?.[j - 1] ?? 0)
				const cur = rawCost - (u[i0] ?? 0) - (v[j] ?? 0)
				if (cur < (minv[j] ?? Number.POSITIVE_INFINITY)) {
					minv[j] = cur
					way[j] = jState.j0
				}
				if ((minv[j] ?? Number.POSITIVE_INFINITY) < step.delta) {
					step.delta = minv[j] ?? Number.POSITIVE_INFINITY
					step.j1 = j
				}
			}
			for (let j = 0; j <= m; j += 1) {
				if (used[j] === 1) {
					const matchedRow = p[j] ?? 0
					u[matchedRow] = (u[matchedRow] ?? 0) + step.delta
					v[j] = (v[j] ?? 0) - step.delta
				} else {
					minv[j] = (minv[j] ?? Number.POSITIVE_INFINITY) - step.delta
				}
			}
			jState.j0 = step.j1
			if ((p[jState.j0] ?? 0) === 0) loop = false
		}
		let unwind = true
		while (unwind) {
			const j1 = way[jState.j0] ?? 0
			p[jState.j0] = p[j1] ?? 0
			jState.j0 = j1
			if (jState.j0 === 0) unwind = false
		}
	}

	const rowToCol = new Array<number>(numRows).fill(-1)
	const totalState = { sum: 0 }
	for (let j = 1; j <= m; j += 1) {
		const i = p[j] ?? 0
		if (i === 0) continue
		const r = transposed ? j - 1 : i - 1
		const c = transposed ? i - 1 : j - 1
		rowToCol[r] = c
		totalState.sum += cost[r]?.[c] ?? 0
	}
	return { rowToCol, totalCost: totalState.sum }
}
```
