# Campaign Index (`.orkestrel/infer/`)

Start here for the `@orkestrel/infer` flagship model, offload, `@orkestrel/cortex`, and `hearth` campaign. Historical plans, retrospectives, and probe dumps (`2026-12-02` to `2026-12-26`) live in git at tag `archive-wave4-2026-12-28` (and earlier Steps 1–4 at tag `v0.0.1`, `60bd63db`).

## The Seven-Statement Mental Model

1. **Trunk.** One frozen base model (`refine2`, `1.06B`) handles fuzzy human input, compact structured plans, and plain-language answers.
2. **Adapter.** Five small uniform `r=8` add-on weight files sit on `refine2`: `tabular`, `reason`, `claims`, `turn`, and `module`. One group of five is an adapter set (`set2`).
3. **Contract.** Each adapter emits one closed JSON schema. `@orkestrel/cortex` checks it and runs deterministic Orkestrel packages to compute exact verdicts, math, and dual `.ts`/`.js` code drafts.
4. **Host.** `hearth` runs the trunk and adapters inside one Chromium tab under a `1,316.00 MiB` tab+VRAM budget.
5. **Offload.** Deterministic pure-TypeScript tools across layers `0`–`5` (`contract`, `codec`, `html`, `intake`, `csv`, `database`, `image`, `reason`, `memory`, `interpret`, `pdf`) carry every exact task outside the model.
6. **Evidence.** Dev reads are capped at `20`, promotion requires a `4`-part paired McNemar gate, and sealed looks are reserved for the frozen shipped stack (`0` looks consumed).
7. **Release and storage.** Sixty published packages release in layers `0`–`8` (`28/60` live and pushed as of `2026-12-28`). Artifacts sit in one mirrored tree across local storage and Google Drive.

## File Map and Read Order

| Path | Role |
| --- | --- |
| [`plan.md`](plan.md) | Goal, exit bar, `## State`, `## Sequence`, decisions, `## Deferrals`, and `#kill-rented-gpu` anchor |
| [`tenets.md`](tenets.md) | Standing engineering, browser-budget, merge, replay, naming, kill-bar, and operations laws |
| [`designs/lineage.md`](designs/lineage.md) | Canonical digests, sealed-look ledger, mirrored storage tree, and `/v1` vs `/v2` wire boundary |
| [`research/models.md`](research/models.md) | `refine2` scoreboard, forensic root causes, Hybrid `module-plan` probes, `set2` run sheet, and GGUF/DeltaNet invariants |
| [`research/offload.md`](research/offload.md) | Deterministic offload placement DAG, verified probe metrics, and `StaticVectorizer` `"OSV1"` proof |
| [`research/provenance.md`](research/provenance.md) | Allowed/banned teachers and datasets, air-gapped `bge-m3` decontam, exposure caps, and quarantines |
| [`research/evaluation.md`](research/evaluation.md) | Seven extraction rules, McNemar gate, quantization admission limits, and `v3.1` holdout rules |
| [`research/frontiers.md`](research/frontiers.md) | Frontier equations and `P1`–`P7` micro-probe table |
| [`kills.md`](kills.md) | Closed permanent `KILL` ledger (`0` active hours) |
| [`gaps.md`](gaps.md) | Sibling-library defects and extraction follow-ups with reopen triggers |
| [`ledger.md`](ledger.md) | Active chronological unit log (`2026-12-26` forward) |
| [`../release.md`](../release.md) | Live Option A layer-by-layer npm release wave (`28/60` pushed; paused after layer 2) |
| [`../debrief.md`](../debrief.md) | Open `D<n>` process carriers |

## Identifier Law

- `layer 0`–`layer 8`: fleet dependency layers only (written out, never colliding with probe IDs).
- `D<n>`: process debrief carriers reserved for `../debrief.md`.
- `#<n>`: permanent package roadmap items in `ROADMAP.md` (`infer` or `train`).
- `OFF-<n>`: deterministic offload deferrals in `plan.md` `## Deferrals`.
- `ENG-<n>`: engine, `cortex`, `hearth`, or sibling-library deferrals in `plan.md` `## Deferrals`.
- `DATA-<n>`: data, holdout, `kiln`, or Foundry deferrals in `plan.md` `## Deferrals`.

## Old-to-Canonical Crosswalk

| Retired Nickname | Canonical Term |
| --- | --- |
| `1b`, `1b-master` | `flagship` |
| `T0`, `T4K`, `T8K`, `T8K_cool` | `pretrain`, `context4k`, `context8k`, `cooldown` |
| `R0.5_sft`, `R1`, `R2`, `R3` | `refine0`, `refine1`, `refine2`, `refine3` |
| `R2.1` | `refine2` adapter `set2` (adapter-only run on frozen `refine2` trunk) |
| `G6`, `r2-full-1b` | `refine1` adapters (retired), `refine2` adapter `set1` |
| `reason-delegate-off`, `claim-set-off`, `turn-step-off`, `tabular-program-off`, `module-plan-off` | `reason`, `claims`, `turn`, `tabular`, `module` |
| `strict-ts-off` | Killed regression adapter (replaced by `module` plus `AnswerMask` direct-TS fallback) |
| `panel-d-240`, `process-480`, `stress-g1-g7`, `Panel A`, `Panel F` | `gate`, `process`, `stress`, `guard`, `journey` plus `soak` |
| `Z1`–`Z5` | Zero-GPU `refine2` probes (`research/models.md`) |
| `H-CORTEX` | Tightened `@orkestrel/cortex` tabular and module schemas |
| `L1`–`L11` (in `hearth`) | `live` probe with named checks (`stream`, `tabular`, `budget`, `forget`, `math`, `apply`, `ground`, `prefix`, `delegate`, `injection`, `inspect`, plus `module`) |
| `Tiny Giants`, `TG-01..TG-35`, `Wave A/B/N/S` | Offload (`OFF-01..OFF-35`, shipped by release layer) |
| `M-500M` | `compact500m` (planned pruned/distilled sibling derived from `refine2`) |
