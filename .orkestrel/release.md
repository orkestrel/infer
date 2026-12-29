# Orkestrel Fleet Release Wave Plan (`2026-12-28`)

Canonical Option A release wave plan for `60` published packages across layers `0` to `8` (`@orkestrel/publish`). Off-npm private packages (`cortex`, `hearth`, `supervisor`, `tactica`, `kiln`) stay off npm and sync locally after the wave closes.

## Standing Release Directive (`D106`)

Every package bump records a post-final-commit `steps.js` release-chain receipt and omitted-lines trailer in its release commit or wave record. Confirm every published tarball with `window.js --confirm` (`served=true`) before pushing or advancing to the next layer. Never retry an `EOTP`-rejected upload on the same code.

## Published and Confirmed (`47/60`)

### Layer 0 (`1/1` confirmed and pushed)

- `@orkestrel/contract@0.0.34` (`507d25e`): `computeValueDiff`, `applyValueDiff`, `computeSequenceDiff`, `truncateValue`.

### Layer 1 (`12/12` confirmed and pushed)

- `@orkestrel/abort@0.0.27` (`2bf7614`)
- `@orkestrel/budget@0.0.28` (`3ed0246`)
- `@orkestrel/codec@0.0.22` (`ba53fcc`): `ContentChunker` / `chunkBytes` (FastCDC Gear dual-mask, `420.8 MB/s`).
- `@orkestrel/emitter@0.0.26` (`e3163c0`)
- `@orkestrel/html@0.0.33` (`19b65b7`): `HTMLPruner` / `pruneHTML` (CETD text-density boilerplate pruner).
- `@orkestrel/indexeddb@0.0.29` (`f2f18a1`)
- `@orkestrel/intake@0.0.6` (`0b2fa35`): `PatternMatcher`, `repairJSONEnvelope` scalar guard, text sketch kernel, `TextVectorizerInterface` (`coverage?`), `StaticVectorizer` (`"OSV1"` zero-BPE reader), `parseFormattedNumber`, `FuzzyLexicon`, `collectDiverse`, `buildBudgetPreview`.
- `@orkestrel/jsonrpc@0.0.13` (`eeecca4`)
- `@orkestrel/ndjson@0.0.29` (`0b682aa`)
- `@orkestrel/sqlite@0.0.28` (`a681e62`)
- `@orkestrel/timeout@0.0.27` (`c0a41b3`)
- `@orkestrel/wgsl@0.0.16` (`3a96424`) — baseline hardware Dawn reading `113/114` (`computeLogOnePlus` `+6.24e-8`, unchanged from `0.0.15` `65897b6a`); software Dawn `111/111`, `compare.js` `0` bytes changed.

### Layer 2 (`15/15` confirmed and pushed — OTP `371899`)

- `@orkestrel/brief@0.0.38` (`3f5d095`)
- `@orkestrel/console@0.0.31` (`57651d7`)
- `@orkestrel/csv@0.0.27` (`be05e00`): delegates `parseFormattedNumber` to `@orkestrel/intake`; adds `inferTableProfile`.
- `@orkestrel/database@0.0.41` (`e929087`): adds `QuantileSketch` (DDSketch) and `FrequencySketch` (Space-Saving).
- `@orkestrel/form@0.0.36` (`843461c`): rebased over live `0.0.35` (`0949842`).
- `@orkestrel/image@0.0.9` (`ba4f5ae`): adds `IntegralRaster`, `computeOtsuThreshold`, `binarizeSauvola`, `segmentRasterLayout`, `computeDifferenceHash`, `RasterHead`.
- `@orkestrel/msg@0.0.33` (`1ec8646`)
- `@orkestrel/pool@0.0.31` (`369c9cc`)
- `@orkestrel/process@0.0.30` (`d254a9d`)
- `@orkestrel/reason@0.0.34` (`8bfd791`): adds `ScoreCalibrator`, `DriftMonitor`, `Quantity`, `CompactHead`, `TemporalInterval`, `EvidenceMonitor`, `parseFormula`/`parseEquation`, `ConstraintSolver`.
- `@orkestrel/router@0.0.34` (`a2a4583`)
- `@orkestrel/sse@0.0.25` (`5d70b85`)
- `@orkestrel/table@0.0.29` (`5307f15`)
- `@orkestrel/tool@0.0.34` (`3746555`)
- `@orkestrel/websocket@0.0.30` (`9a4291d`)

### Layer 3 (`10/10` confirmed and pushed — OTP `720372`)

- `@orkestrel/lsp@0.0.27` (`536f2e8`)
- `@orkestrel/markdown@0.0.47` (`d18be74`): includes `strike-11` fix (`ea65723`).
- `@orkestrel/qualifier@0.0.38` (`20c4810`)
- `@orkestrel/queue@0.0.37` (`c04bfe6`)
- `@orkestrel/rater@0.0.37` (`24dc6a6`)
- `@orkestrel/relation@0.0.40` (`8eaf87e`)
- `@orkestrel/sea@0.0.34` (`04eb49d`)
- `@orkestrel/server@0.0.40` (`da15965`): includes `SERVER_SCRUB_RECORD_BOUND` fix (`a03f63c`).
- `@orkestrel/terminal@0.0.42` (`712672b`)
- `@orkestrel/workspace@0.0.33` (`dac15d4`)

### Layer 4 (`9/9` confirmed and pushed — OTP `450642`)

- `@orkestrel/guide@0.0.47` (`48db436`): `surface` re-verified on `0.0.47` `dist/`.
- `@orkestrel/mcp@0.0.55` (`505a2c9`): includes `setupServer.test.ts:597` timeout fix (`0efb56b`).
- `@orkestrel/memory@0.0.10` (`5044394`): includes `20c3f77`; live `@orkestrel/intake@0.0.6` `test-distribution` `13/13`.
- `@orkestrel/middleware@0.0.49` (`a9a1dae`)
- `@orkestrel/program@0.0.36` (`d401bb2`)
- `@orkestrel/template@0.0.31` (`47d419c`)
- `@orkestrel/test@0.0.72` (`0196037`): fast-forwarded over live `0.0.71` (`21471b4`).
- `@orkestrel/worker@0.0.39` (`2586fb7`)
- `@orkestrel/workflow@0.0.43` (`8232e00`)

## Remaining Layers (`13/60` — Layer 5 Ready for OTP: `6/7` + `scaffold` after `capture`)

### Layer 5 Prepared (`6/7` Ready for Upload Now — Awaiting OTP)

- `@orkestrel/agent@0.0.69` (`c6f2fca5`) — `steps.js` `exit: 0`, `surface`/`audit` `0`
- `@orkestrel/browser@0.0.52` (`ce9adfb`) — `steps.js` `exit: 0` (`omitted.txt` matches `0.0.51`: 5 Linux-only `/proc`/FIFO cases), `surface`/`audit` `0` (includes `0244e7a` `@orkestrel/intake` fixture fix)
- `@orkestrel/capture@0.0.37` (`140cb4e`) — `steps.js` `exit: 0`, `surface`/`audit` `0` (moves peer `@orkestrel/test` to `^0.0.72`, unblocking `scaffold@0.0.181`)
- `@orkestrel/interpret@0.0.59` (`a0e1443`) — `steps.js` `exit: 0`, `surface`/`audit` `0` (keeps `19ff3f4`; live `@orkestrel/intake@0.0.6` `test-distribution` `11/11`)
- `@orkestrel/pdf@0.0.19` (`56c0c01`) — `steps.js` `exit: 0`, `surface`/`audit` `0` (keeps `2aab7d8`)
- `@orkestrel/probe@0.0.43` (`ef393c0`) — `steps.js` `exit: 0`, `surface`/`audit` `0`
- `@orkestrel/scaffold@0.0.181` (`14ce986cf`) — `7/8` green (`5,303/5,303` tests, `111/111` `test-templates`, `10/11` `test-distribution`); lone `ERESOLVE` awaits live `capture@0.0.37`, then re-run `test-distribution` and upload.

| Layer | Count | Packages (Feature-Committed Repos Marked) |
| :--- | ---: | :--- |
| Layer 5 | `7` | `6/7` ready for OTP; `scaffold@0.0.181` (`14ce986cf`) publishes right after `capture@0.0.37` |
| Layer 6 | `3` | `infer` (`0.0.31 -> 0.0.32`, rebased `143a109` + `ebc17f2` onto `1bef2ab` `Release 0.0.31`; commit `.orkestrel/` before visit), `ollama`, `toolbox` |
| Layer 7 | `2` | `study`, `train` (`0.0.19 -> 0.0.20`, feature `88670a7`: `buildStaticVectorizer` `"OSV1"`) |
| Layer 8 | `1` | `foundry` |

*(Reconciled from live `wave.js --plan`: `1 + 12 + 15 + 10 + 9 + 7 + 3 + 2 + 1 = 60` total.)*

## Closeout Steps After Layer 8

1. Run `scaffold catalog --all` so fleet declarations reflect all relayered exports.
2. Sweep trailing `devDependencies` across catalog repos until clean.
3. Sync private `cortex` and `hearth` onto published registry ranges and update `hearth` local `cortex` tarball.
4. Confirm `test:distribution` passes on `memory`, `csv`, and `interpret`.

RELEASE: OPEN — L5 PREPARED (6/7 READY + SCAFFOLD AFTER CAPTURE), AWAITING OTP
