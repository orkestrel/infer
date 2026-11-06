# What to salvage from `learn`

The inventory of 2026-11-06, after E1 failed and the user asked what can be salvaged in general (O56). No new read backs it, and everything here rests on evidence already in `plan.md` § State and `research/`. Nothing moves from this file without a consumer and the user's word, under `AGENTS.md`'s minimal public API law.

## Keep and move

| What | Evidence | Where it belongs | Before it moves |
| --- | --- | --- | --- |
| **The fill checks,** `scanDecisionModelProposal` and its `matches*` helpers: a value a language model proposes must appear in the message, carry no named doubt, and be stated twice if two fields claim it | **The strongest thing here.** On 1,200 saved language-model-written messages, a 2B model's silently wrong fills go from 21.3 percent to 7.9 with `appears` and `unshared`, and to 2.7 with `typed`, for 11.9 points of right (`research/reader.md`). They import only `contract`, `interpret`, and one `reason` helper | `interpret`, or a small package | A real consumer. It's read on saved replies only, with no fresh model, and only on numbers |
| **Agent's judge readings:** 1,000 human turns, labeled twice, blind, with Mica's and `tev1`'s saved answers | Mica reaches 5 of 15 corrections at `correction` 0.5 and 8 with 4 false at 0.2, and `tev1` says 27 false at 0.5. `agent`'s plan already owes a fit of `STUDY_MEMORY_THRESHOLDS` on labeled rows (O170) | `agent`'s Study visit, as data | Language-model labels on human text, so it informs the fit and doesn't settle it |
| **Law G,** a count joined to another count refuses | Today's floor holds `years` 5 on "for 5 years and 3 months" and `hours` 40 on "for 40 hours and 20 minutes", while "years 3 and 6 months" asks. That's a wrong value in a published package, whatever becomes of `learn` (`designs/partofgroup.md`) | `interpret` | One sealed read on a corpus that didn't prompt it |
| **The method:** sealed predictions, a plain control, blind readers, a hand reading beside any score, and a clean-context differential | It caught what scores and tests didn't: alias arms scoring 0 wrong against 28 of 69 by hand, and a review that failed a tested repair. E1's sealed conditions stopped a result that looked good on its top line | `.orkestrel/methods.md` in `scaffold`, by the debrief | The debrief, already owed |

## Keep where it is, with no consumer yet

- **`inferDecisionModelVocabulary`.** It imports only `contract` and `interpret`, it works, and it found `nights` and `table for`. Mechanical adoption fails on every corpus, so its value depends on a person writing recipes, and no one does outside this package. It could move to `interpret` when a package there declares vocabulary.
- **`known-limits.md`, `designs/partofgroup.md`, and H1's readings:** what the floor misreads on human text, by form. `interpret`'s guide or roadmap should cite them if this folder goes.

## Already delivered, nothing to salvage

The campaign's largest value has left the package already: `reason`, `qualifier`, `rater`, `program`, `contract`, and `interpret` were hardened and published under it, including the refusal laws, `anchor-conflict`, and the failing-open repairs (§ State). `interpret` 0.0.22 is the last of them.

## Leave behind

| What | Why |
| --- | --- |
| **`DecisionModel` as a package** | Its rules half is `program`: it calls `createProgram(buildProgramDefinition(...))`, and the rest is `interpret`'s extractor and the fill checks, wired together. It's a good demo of the composition, and the composition has no consumer. On reader-free human text it doesn't beat a plain rule (`plain/A` leads every held-out cell), and there's no evidence it's safer than one |
| `createRecipe`, `createRestriction`, `createReferral` | A shorthand over `program`. A reader got six of six from it, and it could become a guide example in `program` if anyone asks |
| The E1 classifier and the `dense*` extension | E1 failed its seal, and E2 found no job for it either: `dense*` routing between the judges beat neither a per-label rule by its sealed condition nor a single cutoff on the agent study's rows. Both are left under `tmp/`. `dense*` stays in history at the parent of `a6a25c4` |
| Ask once, the tied rule, and H3 as planned | Each answers a problem only `DecisionModel` has |
| The keyword floor | It reads 76 of 102 against Mica's 79 on one family, and 25.86 against 67.24 on another set. It's a control, and nothing shows it's a judge |
| `tests/setupStudy.ts` and the corpus scripts | They serve this package's reads, and the method above is what's portable |

## What's not established

- The fill checks' 21.3 to 2.7 comes from one 2B model on language-model-written messages, and no consumer has used them. A plain JSON schema catches none of what they catch, but nobody has measured them inside a real tool call.
- Nothing here says a parser couldn't be useful on some host's real traffic, since no such host exists to read.

## Carry check

The user retired the package on 2026-11-06 (`plan.md` O57). Each item this folder leaves open ends with a carrier, under `orkestrel-debrief`'s retention rules, and nothing here is pruned until each carrier has it.

| Item | Carrier |
| --- | --- |
| Law G, and "for 5 years and 3 months" holding 5 | the design session, for `interpret` on the user's word |
| `interpret`'s known misreadings: `known-limits.md`, `designs/partofgroup.md`, D18, D19, D22, and D25 | the design session, for `interpret`'s guide or the scaffold roadmap |
| The shared-unit problem of H3, and D24: 3 `hours` rows on M3 | the same, since it's `interpret`'s reading and no longer this package's step |
| G1, G2, and G3, the library gaps | the design session, for the scaffold roadmap, or dropped if no consumer remains |
| E1's 1,000 labeled turns, E1 and E2's saved judge answers, and the 0.65 lead | the Study visit's threshold fit. They live under `tmp/`, so `tmp/` waits for it |
| The fill checks and the proposal function | git history, on a consumer's arrival |
| The method, and this campaign's process findings, stale stack tarballs included | the debrief |
| M5, M7, and M10; O21's `dense*` question; D1 to D9, D14, D16, D23, D26, D28, D29, D31, and D33 | dropped with the package: each is a step of, or a defect in, code that's retiring |
| D10, D11, D13, and D15, dependency and host readings | dropped: live state of this checkout |

## The prune, when it comes

Present it to the user first. It removes `.orkestrel/learn/` and `tmp/`, about 4.5 GB, with git history as the archive. The source, tests, and guide stay in the tree, unpublished.
