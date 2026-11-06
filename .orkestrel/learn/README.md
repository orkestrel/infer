# Decision model campaign

The tracked record of the provisional package `@orkestrel/learn`: an environment-agnostic decision model, made and trained in TypeScript on the Orkestrel packages. `@orkestrel/scaffold` `.claude/rules/campaign.md` governs this folder.

## Read order

1. This file.
2. `plan.md` § Goal, then § State; its last row is the next action.
3. `research/distillate.md`: what the research recommends, what exists, and what was measured.
4. `research/reuse.md`: which fleet package owns which job.
5. `research/report.md` and the rest of the folder, as the next action needs them.

## File map

| File | Holds |
| --- | --- |
| `plan.md` | the goal and exit criterion, § State, rulings, open decisions, deferrals with their triggers, and the sequence |
| `ledger.md` | one row per dispatched unit and per user ruling on routing or scope |
| `gaps.md` | library gaps this package found in the fleet, each with its reopen trigger |
| `research/distillate.md` | a cited reading of every delivered document: Jev, the idea, proposed seams, implemented versus proposed, measured results, stated constraints, and a staleness table |
| `research/code.md` | a cited reading of the source at the baseline: module map, model mechanics, overlaps, wrappers, test coverage, unreachable branches |
| `research/reuse.md` | the fleet package behind each job of the decision model, and the ruling on each overlap |
| `research/conventions.md` | what worked and failed in the `@orkestrel/agent` campaign: what a decision model owes Agent, API shapes, experiment rules, and measurement rules |
| `research/battery.md` | the policy battery's ruling, where each arm wins, whether the choice matters, and its limits and deviations |
| `research/battery/` | the battery's harness, its raw runs, and its one analysis output; copy the TypeScript into the runtime probe directory to rerun it |
| `research/headtohead.md` | the head-to-head's ruling against `threshold`, the lead-arm reading, the post-hoc comparison of mixes, and what the refusal signals know |
| `research/headtohead/` | the head-to-head's harness, sessions 4 to 6, its raw runs, and both analysis outputs; it reads `research/battery/lab.ts` and `real-1.json` to `real-3.json` when rerun |
| `research/hosts.md` | whether a fit and its choices agree across Node and Chromium, and where a fit spends its time |
| `research/hosts/` | that reading's harness and comparison output; copy the files into the runtime probe directory to rerun it |
| `research/seam.md` | R1: how often `interpret` silently fills a wrong value, the plain defects behind it, and whether a head compiles to a `reason` definition |
| `research/seam/` | that reading's recipes, generator, scorer, audit, brief, frozen digests, and outputs; its corpus waits on D16 |
| `research/failopen.md` | the read-only audit of the family's fail-open defaults, each row marked |
| `research/refusal.md` | what refusing by default did to `interpret`, each behaviour scored as its own column |
| `research/reader.md` | the language-model reader's readings: with the true recipe, the whole route, a third vendor, the larger reader, and the recipe rule |
| `research/skeleton.md` | what the first run of one real decision through the family's local builds found, before M1's code |
| `research/report.md` | the supplied research report, byte for byte |
| `research/sources.md` | the primary sources an earlier session checked, and the proposals it did not reproduce |
| `research/applied.md` | the earlier session's interpretation of the report: intent, the Jev ruling, calibration limits |
| `research/model.md` | the numerical mechanism: equations, parameter counts, regret accounting |
| `research/roadmap.md` | the earlier session's experiment sequence and its acceptance stops |
| `designs/brief.md` | the design round's brief for the `@orkestrel/agent` campaign's session: the ask, the evidence and its limits, the gap to the Jev shape, and the decisions it owns |
| `designs/application.md` | how the cost experiment runs, its recipe, its boundaries, and its extension rules |
| `designs/study.md` | the numerical Study of the learner: settings, the loss table, how to retain a run |
| `designs/interface.md` | the visual tokens and interface map of the study page |
| `designs/policies.md` | the policy battery: populations, arms, controls, and the rulings fixed before its data |
| `designs/headtohead.md` | the fresh head-to-head of the dense policy, the linear policy, and their mixes against `threshold`, with its rulings fixed before its data |
| `designs/settled.md` | the settled ruling the family builds to: refuse by default on `@orkestrel/contract` |
| `designs/semantics.md` | the semantic design `designs/settled.md` replaced, kept for its reasoning |
| `designs/reasonrelease.md` | the `reason` release brief, with its version, migration table, and release commit replaced by `plan.md` O24 |
| `designs/route.md` | the skeleton's route: what the composed model builds, cuts, and reports |
| `designs/askonce.md` | M5's written contract, on paper: candidate state apart from confirmed state, the exchange, and its invariants |
| `designs/partofgroup.md` | a number that's only part of a group, on paper: its rate per corpus, the candidate laws replayed, and what stays a known limit |
| `designs/salvage.md` | what to keep from this package, where it belongs, and what to leave behind, after E1 failed |
| `designs/shapeshape.md` | how `@orkestrel/contract` publishes a nested `shape`: the routes ruled, the category built, the schema's limit, and the take-up |
| `family-audit-verdict.md` | the verdict of the independent read of `qualifier`, `rater`, and `interpret`, until its last row closes |
| `known-limits.md` | what `interpret` reads wrong and keeps under the freeze, each with its example message, for M3 to read |
| `codex.md` | the second readings owed by a different model, ordered by what a wrong answer would cost |

## Baseline

Commit `87a6463` holds the delivered tree unchanged. Every file the cleanup removed stays readable through `git show 87a6463:<path>`: `reports/` holds the raw study measurements, the verification logs, and the sealed Study evidence, `reference/` holds the feasibility archive, and `configs/premium.json` holds a consumerless ruling that the study's select and listbox controls stay native.

## Id law

Every id is numbered for life and never reused.

| Prefix | Names | Home |
| --- | --- | --- |
| `O` | a ruling, quoting the user where the user gave it | `plan.md` § Rulings |
| `F` | a verified fact | `plan.md` § Rulings |
| `Q` | a decision only the user can make | `plan.md` § Decisions |
| `D` | a deferral with its reopen trigger | `plan.md` § Deferred |
| `G` | a library gap | `gaps.md` |
