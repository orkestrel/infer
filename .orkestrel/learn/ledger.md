# Decision model campaign ledger

One row per dispatched unit and per user ruling on routing or scope. The carrier names the tracked record that absorbed the result.

| Date | Unit | Role | Carrier |
| --- | --- | --- | --- |
| 2026-11-03 | the user opened the work: clean up, align with the Orkestrel packages, hand off when ready | user | `plan.md` O1 |
| 2026-11-03 | routing: Codex dark; absorb, distill, and map on Cursor Grok 4.7 | user | `plan.md` O4 |
| 2026-11-03 | baseline gates without a build | `verifier`, Claude Haiku 5.5 | `plan.md` § State |
| 2026-11-03 | baseline build and browser gates | `verifier`, Claude Haiku 5.5 | `plan.md` § State |
| 2026-11-03 | absorbdocs: distill the delivered documents | `grok`, Cursor Grok 4.7 | `research/distillate.md` |
| 2026-11-03 | absorbcode: map the source and its overlaps | `grok`, Cursor Grok 4.7 | `research/code.md` |
| 2026-11-03 | ecosystem reconciliation | `orkestrel`, Claude Sonnet 5.5 | `research/reuse.md`; `gaps.md` |
| 2026-11-03 | process consultation with the `@orkestrel/agent` campaign's session, at the user's request | `planner`, Claude Opus 5.5 | `plan.md` |
| 2026-11-03 | tree-wide gates at `45455f7`: green, `npm test` 819 passed and 2 skipped | `verifier`, Claude Haiku 5.5 | `plan.md` § State |
| 2026-11-03 | one objective review on 11 claims, with Codex dark: 9 confirmed, claim 3 unresolved, claim 8 broken. Writer Claude Opus 5.5 and reviewer share a vendor, so agreement shows less. | `reviewer`, Claude Sonnet 5.5 | commit `8542fd4` message |
| 2026-11-03 | scoped gates at `8542fd4`: green | `verifier`, Claude Haiku 5.5 | `plan.md` § State |
| 2026-11-03 | fix-round re-audit of 5 claims: 4 confirmed, claim 4 found one vacuous assertion in the Chromium test. The depth search stops here: the repair adopts the prescribed form and closes with a mutation probe. | `reviewer`, Claude Sonnet 5.5 | the message of the commit after `8542fd4` |
| 2026-11-03 | the user deferred the worker route: keep it understood, do not chase it | user | `plan.md` O9 |
| 2026-11-03 | the user asked to push the five policies for decision quality and choose the best | user | `plan.md` O10; `designs/policies.md` |
| 2026-11-03 | design and convention consultation with the `@orkestrel/agent` campaign's session, at the user's request | `planner`, Claude Opus 5.5 | `research/conventions.md`; `designs/policies.md` amendment |
| 2026-11-03 | battery review on 7 claims and 6 ruling statements, with Codex dark: 6 claims confirmed, claim 7 broke three statements on wording. Writer Claude Opus 5.5 and reviewer share a vendor, so agreement shows less. | `reviewer`, Claude Sonnet 5.5 | `research/battery.md` |
| 2026-11-03 | the user chose the recommended round: quality first, performance after, the dense policy measured against `threshold`, and a mix with the linear policy tested | user | `plan.md` O11; `designs/headtohead.md` |
| 2026-11-03 | pre-launch review of the head-to-head on 8 claims, with Codex dark: 7 confirmed, claim 8 and one outside finding hardened the rulings before any fresh data. Writer Claude Opus 5.5 and reviewer share a vendor, so agreement shows less. | `reviewer`, Claude Sonnet 5.5 | `designs/headtohead.md` |
| 2026-11-03 | result review of the head-to-head on 7 claims, with Codex dark: verdicts and lead-arm reading confirmed, claims 1, 4, 5, and 7 broke wording and omissions, all corrected with no verdict moved. No fix round opens for prose alone. | `reviewer`, Claude Sonnet 5.5 | `research/headtohead.md` |
| 2026-11-03 | the user ruled to carry `dense*` as an override, and to update `src` then `app` | user | `plan.md` O12 |
| 2026-11-03 | scoped gates at `a548193`: green | `verifier`, Claude Haiku 5.5 | the message of the commit after `a548193` |
| 2026-11-03 | learner defaults review on 7 claims, with Codex dark: 4 confirmed, claims 2, 4, and 5 broke. Writer Claude Opus 5.5 and reviewer share a vendor, so agreement shows less. | `reviewer`, Claude Sonnet 5.5 | the message of the commit after `a548193`; `gaps.md` G3 |
| 2026-11-03 | fix-round re-audit of 2 claims at `def7cca`: both confirmed. Refusing a class instance is deliberate, and the `RegressionOptions` remarks now state it. | `reviewer`, Claude Sonnet 5.5 | the message of the commit after `1ef277d` |
| 2026-11-03 | tree-wide gates at `1ef277d`: the journey failed in both viewports on an assertion that held only when `dense` won, and `npm test` stopped there. Every other named gate passed. | `verifier`, Claude Haiku 5.5 | the message of the commit after `1ef277d` |
| 2026-11-03 | study review on 9 claims, with Codex dark: claims 1 to 5, 7, and 9 confirmed with caveats, claims 6 and 8 found a break and a gap. Writer Claude Opus 5.5 and reviewer share a vendor, so agreement shows less. | `reviewer`, Claude Sonnet 5.5 | the message of the commit after `1ef277d` |
| 2026-11-03 | the user made this session the implementer and the `@orkestrel/agent` campaign's session the designer, to start when it says it is ready | user | `plan.md` O15 |
| 2026-11-03 | the `@orkestrel/agent` campaign's session opened the design round and asked for one message on the goal, the surface, the results, the decisions, and the call site | user, through that session | `plan.md` O16 |
| 2026-11-03 | release visit under `OLLAMA_HOST=http://127.0.0.1:1`, at the user's ask through that session: green at `7eae8eb`, with `compare` unanswered because the package is unpublished | Orchestrator | `plan.md` § State, D15 |
| 2026-11-03 | R1 writer: 240 messages from a brief, blind | Cursor Grok 4.7 | `research/seam.md` |
| 2026-11-03 | R1 writer: the same 240 cases, blind | Claude Haiku 5.5 | `research/seam.md` |
| 2026-11-03 | extra cell writers: three cells of 120 messages each, one fresh thread per cell, blind | Cursor Grok 4.7 | `research/seam.md` |
| 2026-11-03 | extra cell writers: the same three cells, one fresh thread per cell, blind | Claude Haiku 5.5 | `research/seam.md` |
| 2026-11-03 | R2 scored on R1's corpus and the three cells, at the design session's word, with every silent row of R1 and c1 read back | Orchestrator | `research/seam.md`; `plan.md` F19 |
| 2026-11-03 | T0 on the frozen rule at the design session's word: the census, `leftover` as advisory, and the floor and oracle alias lists | Orchestrator | `research/seam.md`; `plan.md` F20 |
| 2026-11-03 | T1 alias lane: up to 8 aliases a field for 9 recipes, blind | Cursor Grok 4.7 | `research/seam.md`; `plan.md` F21 |
| 2026-11-03 | T1 alias lane: the same input, blind | Claude Haiku 5.5 | `research/seam.md`; `plan.md` F21 |
| 2026-11-03 | T1b word lane: up to 8 aliases and 4 units a field for 9 recipes, blind | Cursor Grok 4.7 | `research/seam.md`; `plan.md` F22 |
| 2026-11-03 | T1b word lane: the same input, blind | Claude Haiku 5.5 | `research/seam.md`; `plan.md` F22 |
| 2026-11-03 | the user said the model is the composed family, not a trained head, through the design session | user, through that session | `plan.md` O20 |
| 2026-11-03 | the user ruled that the default must refuse, with the schema declaring required or optional, through the design session | user, through that session | `plan.md` O21 |
| 2026-11-03 | the user ruled on the empty qualification and the `incomplete` status, through the design session | user, through that session | `plan.md` O22; `designs/semantics.md` |
| 2026-11-03 | the user removed the viewer and the Codex gate, through the design session | user, through that session | `plan.md` O23; `codex.md` |
| 2026-11-03 | the user removed version bumps from the stack: corrections commit, dependents pin local builds, through the design session | user, through that session | `plan.md` O24 |
| 2026-11-03 | fail-open audit across six packages, read-only, at the design session's word | Orchestrator | `research/failopen.md`; `plan.md` F25 |
| 2026-11-03 | T1c on the frozen rule at the design session's word, with no lanes: words fitted from one writer's messages, read on the other's | Orchestrator | `research/seam.md`; `plan.md` F24 |
| 2026-11-03 | the missing field at a gate, run end to end against the checkouts' builds at the design session's word | Orchestrator | `research/seam.md`; `plan.md` F23 |
| 2026-11-03 | tree-wide gates at `f1f5a14`: green, `npm test` passing every suite in its chain | `verifier`, Claude Haiku 5.5 | the message of the commit after `f1f5a14` |
| 2026-11-03 | fix-round re-audit of 4 claims at `f1f5a14`: claims 1, 3, and 4 confirmed, claim 2 found an exact tie named a winner. The repair adopts the form it prescribed and closes with a mutation probe. | `reviewer`, Claude Sonnet 5.5 | the message of the commit after `f1f5a14` |
| 2026-11-04 | `qualifier` built to the settled ruling, and its review's fixes | Orchestrator; `reviewer`, Claude Sonnet 5.5 | `qualifier` `45bf499`, `32da0ee` |
| 2026-11-04 | `rater` built to the settled ruling, and its review's fixes | Orchestrator; `reviewer`, Claude Sonnet 5.5 | `rater` `3c5009d`, `fb78d84` |
| 2026-11-04 | `interpret` built to the settled ruling, with no fill by position at the design session's word; the number reader; its review's fixes, each behaviour scored as its own column | Orchestrator; `reviewer`, Claude Sonnet 5.5 | `interpret` `ff79995`, `854cb85`, and the commit after it; `research/refusal.md` |
| 2026-11-04 | a cold read of `reason`: an unread rule could return success, parity had two counterexamples, padded membership was wider than ruled, the door parsed before refusing. Fixed | Orchestrator; `reviewer`, Codex GPT-6 Astra, through the design session | `reason` `ec5add2`, `3b2366d` |
| 2026-11-04 | the skeleton's route, at the design session's word | Orchestrator | `designs/route.md` |
| 2026-11-04 | the user made Codex the default engine, kept Claude for where it is needed, and ordered a strict realignment with the plan and the rules | user | `plan.md` O25 |
| 2026-11-04 | gates for `reason`, `qualifier`, `rater`, and `program`, 20 read bare, all exit 0 | `verifier`, Codex GPT-6 Luna | `reason` `64289bf`; `qualifier` `a2fc74e`; `rater` `ec9e642`; `program` `1c744e8` |
| 2026-11-04 | `program`'s one review on numbered claims, and a re-audit of `reason`'s repaired settle-loop claims | `reviewer`, Codex GPT-6 Astra | the commits that close them |
| 2026-11-04 | gates for `reason`, then `program` and `interpret`, read bare, all exit 0 | `verifier`, Codex GPT-6 Luna | `reason` `2e93149`; `program` `11033b8`; `interpret` `0e776fd` |
| 2026-11-04 | brief-write: the settled ruling in `brief`; and rows 7, 8, and 9 on `interpret`, the last on its assignment | `astra`, Codex GPT-6 Astra | `family-audit-verdict.md`; the commits that close them |
| 2026-11-04 | the user withdrew the deferral of `contract`'s nested `shape` gap: it lands in this wave, in parallel | user | `plan.md` O26 |
| 2026-11-04 | independent read of `qualifier`, `rater`, and `interpret`: three High rows on `interpret`, run by the design session | `reviewer`, Codex GPT-6 Astra | `family-audit-verdict.md` |
| 2026-11-04 | family-fix: rows 1, 2, 3, 5, and 6 of that read, on `interpret` | `astra`, Codex GPT-6 Astra | `family-audit-verdict.md` |
| 2026-11-04 | one pass on `reason`'s one settle loop at `3b2366d`: a failed proof refused the run, a proof line read as a rule's final state, and the generated row skipped 116 of 400 sets. No reader takes the trace as the answer, depth counts alike, and no run succeeds beside an unread rule | `reviewer`, Codex GPT-6 Astra | the commit that closes it |
| 2026-11-04 | contract-shape: how `contract` publishes what a nested `shape` is | `analyst`, Codex GPT-6 Astra | `designs/shapeshape.md` |
| 2026-11-04 | contract-write: that ruling in `contract`, then `rawShape`'s refusal paths | `astra`, Codex GPT-6 Astra | `contract` `c2ae2db` |
| 2026-11-04 | gates for `contract`, read bare, all exit 0 | `verifier`, Codex GPT-6 Luna | `contract` `c2ae2db` |
| 2026-11-04 | one review of `contract` `c2ae2db`, on an engine that did not write it, as the user's "when they are needed": a parsed result its own guard refused, `is` exponential on cyclic data, one false schema sentence, `reason`'s stale `FAULT_KINDS`, and six mutations no test caught | `reviewer`, Claude Opus 5.5 | `designs/shapeshape.md`; the commit that closes it |
| 2026-11-04 | contract-write: closing that review, with cycle before depth, on a `verifier`'s bare gates | `astra`, Codex GPT-6 Astra; `verifier`, Codex GPT-6 Luna | `contract` `aadb739` |
| 2026-11-04 | re-audit of `contract` `aadb739`: claims 2 and 4 held, the exponential gone, and claims 1, 3, 5, 6, 7, and 8 failed, with no new wrong answer from the repairs | `reviewer`, Claude Opus 5.5 | this `plan.md` § State |
| 2026-11-04 | `reason`'s `faultShape` against `isAuditFault`, found by `brief`'s writer, with a parity test and real runs on all four reasoners | `astra`, Codex GPT-6 Astra; `verifier`, Codex GPT-6 Luna | `reason` `578473b` |
| 2026-11-04 | `brief` on the settled ruling, its gate opening only on `met` | `astra`, Codex GPT-6 Astra; `verifier`, Codex GPT-6 Luna | `brief` `c291c33` |
| 2026-11-04 | `interpret` rows 7 to 12, each scored as its own column, rescored here on every row | `astra`, Codex GPT-6 Astra; `verifier`, Codex GPT-6 Luna | `interpret` `f999cbb`, `f65b39e`; `research/refusal.md` |
| 2026-11-04 | mutation probes on 46 earlier repairs, 39 held, then a named test for the 5 survivors and 2 hung guards | `builder`, Codex GPT-6.1 Sol; `verifier`, Codex GPT-6 Luna | `reason` `cb76b97`; `qualifier` `7e8bcfb` |
| 2026-11-04 | M1, the decision model's baseline, on a `verifier`'s bare gates, after the user found its layout messy and it moved to the rules' places | `astra`, Codex GPT-6 Astra; `verifier`, Codex GPT-6 Luna | `learn` `507e759` |
| 2026-11-04 | review of M1 on 13 claims: 12 failed, the failures reproduced here, and one read a wrong decision past an authority's limit from `interpret` reading `3 000 000` as 3 | `reviewer`, Claude Opus 5.5 | this `plan.md` § State |
| 2026-11-04 | User ruling: M3's message writer is `grok` on the Cursor bench, Grok 4.7 Extra High, past § Roles, which gives `grok` reading jobs (`plan.md` O34) | user, through the design session | `plan.md` O34 |
| 2026-11-04 | Recipe-only read of the authoring form, a `reviewer` job, ran on Claude Sonnet 5.5, where § Roles' Claude column names Opus. Its result stands as a fresh reader's, and the deviation is recorded here | `reviewer`, Claude Sonnet 5.5 | `research/skeleton.md` |
| 2026-11-04 | Gates at `interpret` `5c428b3` and `74afa82`, and `learn` `ce8dca2` and `fcd9652`, run and read by the Orchestrator. A `verifier` lane failed in its harness on the first, by a 30 second tool timeout. The other three should have gone back to `verifier`, as § Routing says, and a `verifier` reads the current heads whole to close that | Orchestrator; `verifier`, Codex GPT-6 Luna | the commits named |
| 2026-11-04 | M2's whole-model row, rescored independently from saved replies. A `checker` on Luna stopped twice without writing a scorer, at low and high effort, so the Orchestrator wrote `tmp/m2/rescore.mjs` from the brief's definition, reusing only the writer's recipe construction, and a `checker` ran it and compared | `checker`, Codex GPT-6 Luna; Orchestrator | `research/reader.md` |
| 2026-11-04 | M3's second scorer, written in a clean context from the definition alone. A broad search showed it plan State and Rulings rows, it stopped and said so, and the Orchestrator ruled that doesn't void the unit, because none holds scorer logic. Its report says "the user" ruled that, which a child sees for the Orchestrator's turn. The design session records it with no rerun | `astra`, Codex GPT-6 Astra; Orchestrator | `tmp/m3-scorer/report.md` |
| 2026-11-04 | M3's writer driver dispatched to `builder` on Sol, though § Routing sends a unit holding termination handling or a retry class to `astra` or `opus`. Not interrupted, and `astra` in a clean context reads and repairs those two paths before the run is detached | `builder`, Codex GPT-6.1 Sol; `astra`, Codex GPT-6 Astra | `tmp/m3-writer/report.md` |
| 2026-11-04 | M3's scorers read 1,425 comparisons with zero differences before the freeze, on a third `astra`'s harness run fresh by `checker`. One difference found and ruled first: an answer recorded on a trace whose decision came before it | `astra`, Codex GPT-6 Astra; `checker`, Codex GPT-6 Luna | `tmp/m3-parity/check-report-2.md` |
| 2026-11-04 | Ruling on the writer driver's orphaned lane process: it drains before it recovers, reading the lane's published tickets and owner, with no token or wrapper, and a finished orphan's journal is accepted rather than requested again. That adds one protocol step to a throwaway, as a design ruling under § Size gate. `lane.ts`'s owner-publication gap went to the scaffold thread, and `agent/tmp/units/lane-clear.ts` is the 3 am procedure | design session, under `plan.md` O35 | `tmp/units/m3-writer-paths-brief-2.md` |
| 2026-11-04 | Writer driver's `#save`, repaired by the Orchestrator, with a failing test and a mutation: the corpus takes accepted attempts only, and the audit preserves the others, marked. Group 1 and the drain stay open, deferred with this trigger: any detached run of this driver. M3's writer and any post-fix batch run attended, by the design session's ruling, and `checker` verifies the corpus from the journals before it freezes | Orchestrator, under `plan.md` O35 | `tmp/m3-writer/save-fix.log` |
