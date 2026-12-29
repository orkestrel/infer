# Lineage, Digests, Storage Tree, and Wire Boundary

Canonical tracked record of immutable artifact digests, sealed-look counts, the mirrored storage tree, and the `/v1`-to-`/v2` wire-contract boundary. External absolute filesystem paths are omitted per `.claude/rules/campaign.md`.

## 1. Canonical Model and Artifact Digests

Merge count note: `refine2` (`d4f627e8...`) is **Merge #1 off `cooldown` (`T8K_cool`)** and **Merge #3 across the full `refine0 -> refine1 -> refine2` lineage** under the `4`-merge `F32`/`BF16` cap. Verify exact prior merge receipts before opening `refine3`.

| Canonical Name | Former Name | Format / Size | SHA-256 Digest | Role / Status |
| --- | --- | --- | --- | --- |
| `cooldown` | `T8K_cool` | `F32`/`Q8_0` | `f6fd4dd79fab8b1df74d1c72ecabdcf9edb9d6ffdb139189a67e7f1653e70549` | Pretrain base feeding `refine2` |
| `refine1` | `R1` | `F32`/`Q4_K_M` | `ae35d9e02a09ef0f393ee351919378982ba4f4fc0e4cec5f6a586cf737d595ec` | Archived prior trunk (still pinned in `hearth` until `ENG-01`) |
| `refine2` (`BF16`) | `R2` trunk | `BF16`, `2,119,730,592 B` | `d4f627e8a3bb30731a97369aa3b64d3311ab08945a3f551f51ff548ff1b73e86` | Frozen flagship trunk (`add_bos_token=true`, `bos_token_id=32766`) |
| `refine2` (`Q8_0`) | `R2` `q8_0` | `Q8_0`, `1,126,860,192 B` | `2f10866f143b6decb0ca4767f91d63dd431f186a3071538513a7763c742cb410` | Local high-precision quantized trunk |
| `refine2` (`Q4_K_M`) | `R2` `q4_k_m` | `Q4_K_M`, `647,071,136 B` | `06eb2921f817f8ae50eceb4a6747b2c6f9e20af838cbb7399a18504c5b28c5f1` | Local browser/compact quantized trunk |
| `StaticVectorizer` (`"OSV1"`) | `static-vectorizer-r2-32k.bin` | `Int8` dict, `8,726,970 B` | `3ab6ac06a471c8b2445c093730e671824d8d7de3e1edad1cf0292bd2afc16ebb` | Zero-BPE whole-word Tier-1 dictionary (`GO`, `p = 1.17e-4`) |
| `refine2/set1` (`reason`, `claims`, `turn`) | `r2-full-1b` `*-off` | `BF16` (`4.70 MB` each) | Sources: `05b85553...`, `88ee1e46...`, `1d575f40...` | Winning `set1` adapters (archive after `set2` clears gate) |
| `refine2/set2` `reason` | `reason-delegate-off` | `BF16`, `4,698,176 B` (`r=8, alpha=16`) | `d170cf94cbd0d944ad9c32681f1cf5d28fa4722e9369034f89241dd8f7e235b3` | `2,604` rows, `loss 1.588 -> 0.00025`, `panel-d` `83.33%` |
| `refine2/set2` `claims` | `claim-set-off` | `BF16`, `4,698,176 B` (`r=8, alpha=16`) | `ba7cedb533a6f6b587b0f84f910d0248c3c2b24d8537c8b67b287d8d77d374d0` | `2,000` rows, `loss 0.126 -> 0.00370`, `panel-d` `100.00%` |
| `refine2/set2` `turn` | `turn-step-off` | `BF16`, `4,698,176 B` (`r=8, alpha=16`) | `790202c33dae1b2458240612efdbd0fc5cf53a28559817aaa14c650e4656d5a9` | `2,800` rows, `loss 2.758 -> 0.00026`, `panel-d` `75.42%` |
| `refine2/set2` `tabular` | `tabular-program-off` | `BF16`, `4,698,176 B` (`r=8, alpha=16`) | `18da5502071682f66b6f9e17f603dea264b1dc5adceade7655cf8b67e97c7dcd` | `2,200` rows, `loss 0.230 -> 0.00116`, `panel-d` `74.58%` |
| `refine2/set2` `module` | `module-plan-off` | `BF16`, `4,698,176 B` (`r=8, alpha=16`) | `c6c958c3e85cdbe7f475915497d2ce08d51517299be929bdc635db2113ba78e9` | `1,800` rows, `loss 1.751 -> 0.00064`, local `tsc`/parity eval pending |

Locked yardsticks (from `OrkestrelData` `baseline-lock.json`): `16M-Final` (`STRONG_PASS`, `96.11%` unseen, `0/240` unsafe), `64M`, `125M`, and `Gate B1` (`Qwen3.5-4B` offline reference).

## 2. Sealed-Look Ledger and `v3.1` Holdout Registry

| Split / Ledger | Looks Consumed | Registry Status |
| --- | :---: | --- |
| `v3` flagship sealed suite | `0 / 2` | Blocked: `G2`, `G4`, `G5`, and `ledger-c` hold `0` entries; `Rung-1` blinded keyed guard is `not-run`. |
| `Rung-2` yardstick (`Look 2/2`) | `1 / 2` | `Look 2/2` saved unspent (`baseline-lock.json`). |
| `Ledger C` | `0 / 2` | Unspent. |

`D0` holdout registry rev 3 holds `455,162` `G3` repository families (`114,374` blocked) and `0` lineage exceptions on `v3`/`G3`/`G5`. `D5` separates seed ranges across `train`, `monitor`, `dev`, `sealed`, and `shadow`.

## 3. Canonical Mirrored Storage Tree (Drive `Orkestrel/` and Local `OrkestrelData/`)

Both roots share the identical relative layout post-Colab disconnect. Receipted filenames inside `feeds/refine2/set2/` and `suites/` stay unchanged so SHA-256 receipts stay valid.

```text
flagship/
  trunks/{pretrain,context4k,context8k,cooldown,refine1,refine2}/
  adapters/refine2/{set1,set2}/{tabular,reason,claims,turn,module}/
  feeds/refine2/{set1,set2}/
  suites/
  evals/refine2/{set1,set2}/
  notebooks/{refine2.set1.ipynb,refine2.set2.ipynb}
baselines/           (local only: 16m, 64m, 125m, 363m final, 4b-adapter)
lakes/v7/            (local only: sovereign-lake v7 + v7-index)
wheels/              (Drive: kiln-0.3.3-py3-none-any.whl)
receipts/            (machine-readable JSON only: manifests, locks, transparency cards)
archive/             (docs/, trunks/refine0, runs/, feeds/, evals/, data/, wheels/, reclaim/)
seals/, seals-backups/  (local only — SACRED: zero reads, moves, hashes, or renames)
```

`reclaim-preview.json` records measured bytes for user-gated deletion candidates (`archive/reclaim` `309.325 GB` total: `checkpoints` `225.980 GB`, `bundles` `83.233 GB`, `dpo-1b-master-v1-lr5e6` `0.103 GB`, `strict-ts-off` `0.005 GB`, `webgpu-bench` `0.004 GB`, `rented-launch.ts`; plus optional `archive/feeds/{g6-*,rlvr-*,v7-363m-*}` `55.866 GB`). No delete runs without explicit user approval per side. `R0.5_sft`, `wheels/kiln-0.3.2`, `wheels/archive`, `feeds/1b-sft`, and `feeds/rung2` stay archived (lineage, frozen-wheel, and exposure-audit protection). Mirrored non-destructively on `2026-12-28` (`2,007 === 2,007` local files, `sealsTouched: false`).

## 4. Wire-Contract Boundary (`/v1` Frozen vs `/v2` Target)

Zero dual-enum schema widening on `/v1` (preserves `SchemaMask` logit masks) and zero rename-only retraining.

### Frozen in Live `refine2/set2` Rows and Weights (`/v1` — Keep Byte-Exact with TSDoc Citation)

| Wire Token / URI | `set2` Feed Exposure | `/v1` Handling | `/v2` Target (Next Feed + Retrain) |
| --- | --- | --- | --- |
| `orkestrel.{tabular-program,reason-plan,claim-set,turn-step,module-plan}/v1` | `4,108×` in prompts | Freeze URI; route internally by single-word key | `orkestrel.{tabular,reason,claims,turn,module}/v2` |
| `'reading'` (`CortexClaimRole`) | `500×` `claim-set`, `37×` prose | Freeze + TSDoc mirror citation | `'measure'` (peer-ratify) |
| `'missing_claim'` (`CortexClaimAbstainReason`) | `400×` `claim-set` | Freeze + TSDoc mirror citation | `'absent_claim'` |
| `'missing_input'` (`CortexTurnWhy`) | `350×` `turn-step` | Freeze + TSDoc mirror citation | `'absent_input'` |
| `'scope_ceiling'` (`CortexTurnWhy`) | `300×` `turn-step` | Freeze + TSDoc mirror citation | `'scope_limit'` |
| `'missing_cell'` (`tabular` abstain) | `550×` `tabular-program` | Freeze wire reason; project if mapped | `'absent_cell'` |
| `CortexReasonPayload.kind` | Every `reason-plan` row | Freeze wire body; already projected to `category` | `category` |
| `turn-step` `target: 'module'` / `why: 'code'` | `100×` `turn-step` | `set2` emits `target: 'module', why: 'code'` (defensive `'code' -> 'module'` router alias kept) | `target: 'module'`, `why: 'module'` |
| `CORTEX_ROUTE_QUESTION` prose | `HeadRecord` digest | Freeze unless refitting linear head | Update on head refit |

### Immediate Pure-TS Renames Safe Without Retraining (`@orkestrel/cortex` and `hearth`)

- Drop `'code'` from `CortexAdapterKey` (key `CortexAdapterMap` on `CortexContractKey`).
- `findNonOverlappingSpan` -> `findDisjointSpan`; `'missing_evidence'`/`'missing_solution'` -> `'absent_evidence'`/`'absent_solution'`; non-wire `'reasoning'` labels -> `'reason'`.
- `HearthShell.ts` `streaming` parameter -> `stream` (or `active`/`streamed` after reading declaration); `HearthMemoryMeasure` `headroom` -> `left` (after reading declaration).
- `studies/cortex/profiles/*.json` and `scenarios/*.json`: hyphenated -> dotted qualifiers (`qwen.08b.json`, `claims.revise.json`, etc.).
- `hearth/tests/probes/hearth-1b-l1-l11.test.ts` -> `live.test.ts`, keyed by semantic check names (`stream`, `tabular`, `budget`, `forget`, `math`, `apply`, `ground`, `prefix`, `delegate`, `injection`, `inspect`, `module`).
- Add `contract: CortexContractId` to `CortexAdapterManifest` at Checkpoint A plus a schema-digest and `HeadRecord`-digest pin test.
