# Ledger

| Date | Unit | Role | Carrier |
| --- | --- | --- | --- |
| 2026-11-22 | User: proceed with item 3's debrief and the folder's re-aim, then stop right before item 4; tell the agent session it can run now | `user` | `plan.md` § State |
| 2026-11-22 | Debrief: the process retrospective and artifact audits | `reviewer`, Claude Sonnet 5.5 | `.orkestrel/debrief.md` |
| 2026-11-22 | Debrief: the instruction audit, subjective lane | `reviewer`, Claude Opus 5.5 | `.orkestrel/debrief.md` |
| 2026-11-22 | Debrief: the instruction audit, objective lane | `reviewer`, Claude Opus 5.5 (holding `analyst`'s lane; Astra dark) | `.orkestrel/debrief.md` |
| 2026-11-22 | `cmp-close-check`: the closure check on item 3's last three repairs (D50): `CLOSURE: CLOSED` | `reviewer`, Claude Sonnet 5.5 | `.orkestrel/debrief.md` |
| 2026-11-22 | User: pause learn at item 3's close; brokerage, then veneer, take the lane (relayed by the taverna Orchestrator, checked against the user's words) | `user` | `plan.md` § State |
| 2026-11-25 | User: resume, after settling whether `reason` and `interpret`, from typed state to text, can improve learn or train; Fable 5.2 for the decision | `user` | `research/narrate.md` |
| 2026-11-25 | `nar-voices`: the blind voices the records are narrated in | `builder`, Claude Sonnet 5.5 | `research/narrate.md` |
| 2026-11-25 | `nar-reword`: 600 sentences reworded, values kept | `distiller`, Claude Haiku 5.5 | `research/narrate.md` |
| 2026-11-25 | `nar-fable`: the plan, design, and decision | `planner`, Claude Fable 5.2 (read-only consultation) | `research/narrate.md` |
| 2026-11-25 | User: interpret's writing side first (stages 1 and 2), then item 4 | `user` | `plan.md` § State |
| 2026-11-25 | `qwn-carry`: item 3's three carried units | `opus`, Claude Opus 5.5 | `plan.md` § Before item 4's design round |
| 2026-11-25 | `qwn-absorb`: Qwen3.5's text model, from its files and llama.cpp | `researcher`, Claude Sonnet 5.5 | `research/qwen.md` |
| 2026-11-25 | `qwn-census`: where learn and train assume Llama | `distiller`, Claude Sonnet 5.5 | item 4's design |
| 2026-11-25 | `qwn-fable`: item 4's first chunk, designed (not yet ruled on) | `planner`, Claude Fable 5.2 (read-only consultation) | item 4's design |
| 2026-11-25 | User: interpret first, with the lane | `user` | `plan.md` § State |
| 2026-11-25 | The reason family's wave released; item 4 resumes | Orchestrator | reason's `.orkestrel/plan.md` |
| 2026-11-25 | User: item 4 reads Ollama's files alone; Hugging Face waits | `user` | `plan.md` § State |
| 2026-11-25 | `qwn-fable`: item 4's first chunk, designed | `planner`, Claude Fable 5.2 (read-only consultation) | `plan.md` § State |
| 2026-11-25 | User: objective, not subjective; the general words, a domain's glossary, and generated records as the dataset for any subject | `user` | `tenets.md` |
| 2026-11-25 | `sub-inside`, `sub-outside`: what our packages hold and what exists outside for subjective training and data | `distiller` and `researcher`, Claude Sonnet 5.5 | `research/subjective.md`, `research/outside.md` |
| 2026-11-25 | `sub-fable`: subjective training and outside data, designed | `planner`, Claude Fable 5.2 (read-only consultation) | `research/subjective.md` |
| 2026-11-25 | User: no hosted-model row in a fit; FinQA first; all of it after learn and train | `user` | `tenets.md` |
| 2026-11-25 | `qwn-oracle`: Qwen3.5's forward against Ollama | `opus`, Claude Opus 5.5 | `research/qwen.md` § 12 |
| 2026-11-25 | User: no fit in item 4; the foundation first | `user` | `plan.md` § State |
| 2026-11-25 | User: train must work too; its proof on the hybrid base restored | `user` | `designs/qwen35.md` § 7 |
| 2026-11-25 | `qwn-types`: the architecture, layouts, reader, and tokenizer | `opus`, Claude Opus 5.5 | `fc3d9e0` |
| 2026-11-25 | `qwn-seal`: the fresh sealed set | `builder`, Claude Sonnet 5.5 | `f9fca92` |
| 2026-11-25 | `qwn-forward`: the hybrid forward, its state rule, and the delta references | `opus`, Claude Opus 5.5 | `a5ec9d8` |
| 2026-11-25 | `qwn-train`: train on the hybrid base, and the real-file reading | `opus`, Claude Opus 5.5 | train `6bd2786` |
| 2026-11-25 | `qwn-kernels`: `convolve` and `recur` compiled and dispatched | `opus`, Claude Opus 5.5 | `0470433` |
| 2026-11-25 | `qwn-chat`: the provider's template option and `QWEN35_CHAT_TEMPLATE` | `builder`, Claude Sonnet 5.5 | `0470433` |
| 2026-11-25 | `qwn-latency`: the judge call's time and a live turn on the real file | `verifier`, Claude Sonnet 5.5 | `9b1b4c2` |
| 2026-11-26 | `qwn-agree`: learn against Ollama on the sealed Qwen3.5 set | `builder`, Claude Sonnet 5.5 | `55533ad` |
| 2026-11-26 | `qwn-guide`: the guide's narrative and README's opening sentence | `opus`, Claude Opus 5.5 | `962ea09` |
| 2026-11-26 | `qwn-falsify`: lane A | `reviewer`, Claude Sonnet 5.5 | `c938f60` |
| 2026-11-26 | `qwn-falsify`: lane B | `reviewer`, Claude Opus 5.5 | `c938f60` |
| 2026-11-26 | `qwn-fixplan` and `qwn-claim7`: the fix and the re-audit's design question, ruled | `planner`, Claude Fable 5.2 (read-only consultation) | `c938f60`, `e1b4ba7` |
| 2026-11-26 | `qwn-fix`: the falsify round's repairs | `opus`, Claude Opus 5.5 | `42369f6` |
| 2026-11-26 | `qwn-verify`: the fix's mutations and the tree-wide gates | `verifier`, Claude Sonnet 5.5 | `e1b4ba7` |
| 2026-11-26 | `qwn-reaudit`: claims 7 and 11 re-verdicted, then R1 and R2 closed | `reviewer`, Claude Haiku 5.5 | `e1b4ba7` |
| 2026-11-26 | User: carry the 450 ms bar to item 5, run the two long service files once, and stop after the first chunk's close | `user` | `designs/qwen35.md` § 10 |
| 2026-11-26 | Debrief: the process retrospective and artifact audits | `reviewer`, Claude Sonnet 5.5 | `.orkestrel/debrief.md` |
| 2026-11-26 | Debrief: the instruction audit, subjective lane | `reviewer`, Claude Opus 5.5 | `.orkestrel/debrief.md` |
| 2026-11-26 | Debrief: the instruction audit, objective lane | `reviewer`, Claude Haiku 5.5 (holding `analyst`'s lane; Astra dark) | `.orkestrel/debrief.md` |
| 2026-11-26 | `qwn-close-verify`: the closing runs' journals and the template mutation | `verifier`, Claude Haiku 5.5 | `.orkestrel/debrief.md` |
