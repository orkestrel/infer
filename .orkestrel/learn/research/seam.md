# The text to `Subject` seam

Readings for the design session's first draft, taken 2026-11-03 on one Windows host: Node 26.13, `@orkestrel/interpret` 0.0.19, `@orkestrel/reason` 0.0.16, no GPU, host CPU about 3.5 percent before each run. `research/seam/` holds the harness and both outputs. The corpus stays out of this repository until the blind author of the plain rule has finished (D16).

## R1: is there a job?

Today's `interpret` on 240 cases across 6 recipes in unrelated domains, each case a `Subject` a writer turned into text. Both writers saw the same cases and only a brief. The recipes, generator, brief, and cases were frozen before either wrote, and `research/seam/frozen.txt` holds their digests. A case is silently wrong when any field holds a wrong value with no question asked about that field.

| Writer | Right | Asked | Silently wrong | One-sided 95 percent lower bound |
| --- | --- | --- | --- | --- |
| Cursor Grok 4.7 | 39 (16.3%) | 72 (30.0%) | 129 (53.8%) | 48.24% |
| Claude Haiku 5.5 | 52 (21.7%) | 18 (7.5%) | 170 (70.8%) | 65.62% |

The committed bar was at least 2 percent on the worst voice, so the seam has a job.

The cleanest subset, with no incidental number, nothing dropped, and the right recipe:

| Writer | Cases | Right | Asked | Silently wrong |
| --- | --- | --- | --- | --- |
| Cursor Grok 4.7 | 51 | 34 | 0 | 17 (33.3%) |
| Claude Haiku 5.5 | 73 | 48 | 0 | 25 (34.2%) |

Why the silent cases went wrong:

| Reading | Grok | Haiku |
| --- | --- | --- |
| Wrong recipe, chosen silently | 47 | 45 |
| Right recipe with a wrong field | 82 | 125 |
| Of those, holding a wrong value at confidence 0.9 or 1 | 40 | 42 |
| Of those, every wrong value positional | 37 | 63 |
| Cases with any positional value: all, right, silent | 154, 21, 129 | 206, 29, 169 |
| An incidental number taken as a field | 59 | 86 |
| Another field's true number in the field | 50 | 71 |
| True values extracted | 240 of 240 | 238 of 240 |
| Action found, domain found | 104, 124 | 155, 184 |

## Plain defects this surfaced

Each reproduces with `assignEntities` at the default similarity, and `research/seam/audit.mjs` holds the checks.

- **A multi-word alias never anchors.** Tokens are single words, so `per head` matches nothing, and the package's own fixture writes `years old`.
- **A word before a period is no anchor.** `tokenize` keeps the period, so `100 guests.` reads `guests.`, and the value falls to positional. Domain keywords lose the same way.
- **Direction-blind distance swaps ordinary English at confidence 1.** `300000 is the amount and 30 is the term` reads `amount` 30 and `term` 300000.
- **Leftover numbers fill optional and required fields.** `back in 2019 the amount is 300000` reads `amount` 2019 at confidence 1 and an absent `fee` 300000 at 0.7, which clears the 0.3 floor.
- **One axis clears the recipe floor.** An action word with no domain word matches the first-added recipe, silently.

## Limits

- There is no human voice, by the user's word (O18). Both writers are language models, and they write digits: of 803 facts per writer, Grok wrote all 803 as digits, Haiku 801 as digits and 2 as the word `once`, and neither used shorthand. Number words and shorthand are therefore unmeasured here.
- The author of these recipes has read `interpret`'s code. Half the cases hold an incidental number and 18 percent drop a required field, by the generator's choice, which is why the cleanest subset is reported beside the total.
- All six recipes share one action, which raises the wrong-recipe count against a host whose recipes differ by action.
- Two voices are too few for a worst-voice claim. Whether the writers kept to reading only their brief is their report and not a check.

## The extra cells

Written on 2026-11-03 for the rule's second reading and not scored yet. Each cell has 120 cases over the same 3 recipes in domains the rule's author has not read, 40 a recipe, and Cursor Grok 4.7 and Claude Haiku 5.5 each wrote all of them in a fresh thread per cell. `research/seam/cells-frozen.txt` holds the digests taken before any writer ran. The recipes and cases wait on D16.

| Cell | What it reads | Design |
| --- | --- | --- |
| c1 | recipes nobody tuned on | R1's design and brief unchanged |
| c2 | shorthand and word forms | writers told to write numbers that way, on round amounts that stay exact, with no incidental number and nothing dropped |
| c3 | an old and a new value in one message | one field states a previous and a current amount in 1 of 4 shapes, 30 cases each, from the same range so bounds cannot separate them, and the label is the current one |

c2 and c3 are stress cells, not estimates of how often such text occurs: every message in them is the hard kind, and their rates are conditional on that.

The form reader, `research/seam/forms.mjs`, changed after the writers ran, because it missed `half a dozen` and `a million and a half` and merged `per thousand` into the next number. It only names a cause, so it cannot move a case between right, asked, and silent, and R1's totals and form census did not change.

## R2: one blind author's plain rule

Read once on 2026-11-03, unchanged, by a rule the design session had a blind `opus` author write from `interpret` and R1's recipe file. The author disclosed reading that file's value ranges, writer wording, and task lines before a correction, so R1's rows flatter it, and c1 is the clean reading. Every writer is a language model. Silent rows in R1 and c1 were all read back, and every label held.

| Corpus | Writer | Right | Asked | Silently wrong | `interpret` silent |
| --- | --- | --- | --- | --- | --- |
| R1, 240, recipes the author read | Grok | 149 | 83 | 8 (3.3%) | 129 (53.8%) |
| R1, 240, recipes the author read | Haiku | 150 | 82 | 8 (3.3%) | 170 (70.8%) |
| c1, 120, recipes it never saw | Grok | 21 | 80 | 19 (15.8%) | 93 (77.5%) |
| c1, 120, recipes it never saw | Haiku | 27 | 72 | 21 (17.5%) | 85 (70.8%) |

It misses both bars, at most 0.5 percent silent and at most 15 percent asked, and asked is 56 to 63 percent on c1 with nothing dropped. On c1 the rule's output is the same against 3 and 9 recipes, because its recipe choice is right on all 120, though the cell's task lines name their domains, which makes that choice easy.

Across R1 and c1, 50 of 56 silent rows are one mechanism: an optional field keeps its default while the message states its value. The field differs by recipe. The rule almost never assigns a wrong number.

These two cells are conditional, not rates, because every message in them is the hard kind.

| c2 by written form, facts read alone | Right | Asked | Silent | Took a misread of its own form |
| --- | --- | --- | --- | --- |
| Rule, shorthand, Grok 30 | 12 | 18 | 0 | 0 |
| Rule, shorthand, Haiku 136 | 39 | 97 | 0 | 0 |
| Rule, word, Grok 437 | 259 | 150 | 28 | 0 |
| Rule, word, Haiku 196 | 111 | 66 | 19 | 0 |
| `interpret`, shorthand, Grok 30 | 0 | 15 | 15 | 4 |
| `interpret`, shorthand, Haiku 136 | 0 | 69 | 67 | 13 |
| `interpret`, word, Grok 437 | 0 | 340 | 97 | 0 |
| `interpret`, word, Haiku 196 | 0 | 89 | 107 | 0 |

| c3 by shape, the corrected field, 30 a shape | Rule, Grok: current, asked, previous, other | Rule, Haiku | `interpret`, Grok | `interpret`, Haiku |
| --- | --- | --- | --- | --- |
| `old-then-new` | 0, 30, 0, 0 | 1, 27, 1, 1 | 9, 2, 13, 6 | 11, 0, 3, 16 |
| `new-then-old` | 0, 30, 0, 0 | 2, 27, 0, 1 | 21, 0, 5, 4 | 8, 0, 3, 19 |
| `self-correction` | 0, 19, 11, 0 | 0, 25, 5, 0 | 6, 0, 18, 6 | 8, 0, 2, 20 |
| `comparison` | 0, 25, 5, 0 | 2, 27, 1, 0 | 5, 0, 13, 12 | 4, 0, 4, 22 |

The rule keeps no last number: it asks on corrections, and it leaks only where a correction carries no change word it knows. It reads no whole case right in c3, because another field also asks.

## T0: what the asks are, and how far aliases reach

Read 2026-11-03 on c1 with the frozen rule, unedited: aliases reach it as data through its recipes argument, and the rest is post-processing of its output. `research/seam/t0.mjs` holds it, and with `leftover` blocking it reproduces R2's c1 table exactly. Language-model writers only, two vendors, real traffic unread by the user's choice. A case with nothing dropped is one where asking is never the right answer.

| c1, nothing dropped, 97 per writer, `leftover` advisory | Grok: right, blocking, advisory, silent | Haiku |
| --- | --- | --- |
| Floor, entity names only | 8, 64, 6, 19 | 5, 72, 1, 19 |
| Authored aliases | 21, 53, 8, 15 | 27, 50, 4, 16 |
| Oracle, authored aliases plus the corpus's own words, top 8 a field | 85, 11, 1, 0 | 69, 22, 3, 3 |
| Oracle, authored aliases plus those words, uncapped | 82, 14, 1, 0 | 65, 27, 2, 3 |
| Oracle, authored aliases plus the other writer's words, top 8 | 84, 11, 1, 1 | 51, 39, 5, 2 |

Corrected 2026-11-03, at T1c: every oracle row holds the authored aliases as well as the corpus's words, which this section did not say. The other writer's words alone read 41.2 and 37.1 percent blocking, not the 40.2 and 11.3 percent below. `research/seam/t1c.txt` reads both.

- The oracle clears a 35 percent bar with authored aliases and its own words, at 11.3 and 22.7 percent blocking, and with `leftover` still blocking at 12.4 and 25.8. With the other writer's words one voice reads 40.2 percent, so a good list from one engine can still miss another.
- Silent falls with coverage: 37 silent rows on one field in c1 go to 0 with the oracle, because a number bound to an unaliased unit is not a candidate to fill anything. So on c1 the believed-default mechanism is mostly an alias gap. This is an upper bound and says nothing about aliases written without seeing the text.
- Uncapped reads worse than a cap of 8, because more aliases add conflicts.
- No false fire with all 9 recipes held: no c1 message takes a wrong recipe and no R1 message is taken by a c1 recipe, on any list.
- Making `leftover` advisory moves little on c1, 62.9 to 54.6 and 55.7 to 51.5 percent, and much on R1, 20.8 to 6.6 and 21.3 to 2.0 percent, where aliases already fit. When a `leftover` doubt fires, the default it doubts is really wrong 46 of 66 times on R1 and 7 of 12 on c1.

## T1: aliases written from public fields alone

Read 2026-11-03 with the frozen rule, unedited. Two lanes, Cursor Grok 4.7 and Claude Haiku 5.5, each in a fresh thread, saw only each recipe's id, name, and domain, and each field's name and entity name, and wrote up to 8 aliases a field. Inputs, brief, and scorer were frozen before either ran. An upper bound by design: language-model writers only, two vendors, real traffic unread by the user's choice.

The committed bar was the off-diagonal worst voice at most 35 percent blocking on c1, silent no higher than the authored list. **It is missed: 38.1 and 48.5 percent, with silent no higher.**

| c1, nothing dropped, 97 per writer, 9 recipes held | Right | Blocking | Advisory, real | Silent | Wrong in `subject` | Asked if `leftover` blocks |
| --- | --- | --- | --- | --- | --- | --- |
| Grok lane, Grok writer, on the diagonal | 33 | 37 (38.1%) | 12, 8 | 15 | 41 | 49 (50.5%) |
| Grok lane, Haiku writer, off | 37 | 37 (38.1%) | 7, 4 | 16 | 38 | 44 (45.4%) |
| Haiku lane, Grok writer, off | 24 | 47 (48.5%) | 11, 8 | 15 | 39 | 58 (59.8%) |
| Haiku lane, Haiku writer, on the diagonal | 28 | 48 (49.5%) | 4, 1 | 17 | 36 | 52 (53.6%) |
| Authored aliases, Grok writer | 21 | 53 (54.6%) | 8, 6 | 15 | 40 | 61 (62.9%) |
| Authored aliases, Haiku writer | 27 | 50 (51.5%) | 4, 1 | 16 | 37 | 54 (55.7%) |

- The diagonal and off-diagonal agree within a point, so aliases written from field names carry no voice effect, and the lane carries about 10 points.
- `campaign.impressions` reads `missing` on 32 of 32 under both lanes for both writers. Without that recipe, off-diagonal blocking is 9.2 and 23.1 percent. Neither lane wrote the writers' word, which came from this package's own writer brief.
- Silent does not move: 15 rows on one field in every column. The lanes wrote synonyms of a field's name, and what sits next to the number on that field is a unit.
- No false fire across recipes: 0 wrong recipes in any cell. Conflicts inside a recipe are few.

Post hoc and no claim: adding the unit words to those two fields alone reads 34.0 and 19.6 percent blocking, silent 5 and 0, because a field named for a concept is the one whose adjacent word is not a synonym of its name.

## T1b: aliases and units written from public fields alone

Read 2026-11-03. Directional, with no bar, and it claims nothing: c1 is development evidence, seen by this session and the design session though not by the lanes, and it can only choose an authoring brief. Two fresh lanes, Cursor Grok 4.7 and Claude Haiku 5.5, saw T1's input and wrote up to 8 aliases and up to 4 units a field, in separate lists. Input, brief, and scorer were frozen before either ran, and `research/seam/t1b-frozen.txt` holds the digests. The frozen rule has no member for a unit, so units reach it as aliases, at the design session's word. Language-model writers only, two vendors, real traffic unread by the user's choice.

A copy of the scoring, written after these figures, reads T1's own lists at T1's exact figures and this round's lists at this round's, in `research/seam/t1b-sanity.txt`, so the scorer does not explain what follows.

| Off the diagonal, nothing dropped, 9 recipes held | Grok lane, Haiku writer: blocking, silent | Haiku lane, Grok writer: blocking, silent |
| --- | --- | --- |
| c1, T1's aliases | 38.1%, 16 | 48.5%, 15 |
| c1, T1b aliases and units | 63.9%, 4 | 58.8%, 19 |
| c1, T1b keeping only units unique in a recipe | 53.6%, 4 | 58.8%, 19 |
| R1, T1's aliases | 20.8%, 6 | 12.2%, 7 |
| R1, T1b aliases and units | 33.0%, 21 | 36.0%, 33 |

- **The procedure does not earn a place.** Blocking is worse than T1's lists on both corpora, and far from the post-hoc 34.0 and 19.6 percent.
- **The gap it was meant to close stays open.** `campaign.impressions` still reads `missing` on 32 of 32 under both lanes. Both listed the field's own name and one synonym among their units, and neither wrote the writers' word. Four blind lists across two rounds have now missed it.
- **One field gained, under one lane.** `solar.sun` goes from 15 silent rows to 0 under the Grok lane, which wrote the bare unit word, and stays at 15 under the Haiku lane, which wrote longer phrases the writers did not use.
- **Shared words cost more than they gave.** Words naming a kind of value land on several fields of one recipe: 21 such words in the Grok lane's lists and 7 in the Haiku lane's. Under the Grok lane on c1, `printing.copies` and `printing.proofs` read `conflict` on 20 messages, and `printing` blocking goes from 18.8 to 90.6 percent. Keeping only units unique in a recipe takes `conflict` on `printing` to 0, and blocking there only to 59.4 percent.
- **`type` doubts appear that T1 did not have.** `printing.rush` reads `type` on 16 and 13 messages, and on R1 so do `loan.income`, `loan.fee`, `catering.deposit`, and `rental.deposit`. The rule raises `type` when a number's own unit is not the field's, so some of this may come from feeding units through the alias channel. A real unit member needs a rule change, and this does not read one.
- **Silent rises on R1,** from 6 and 7 to 21 and 33. `payroll.deductions` accounts for 14 and 17: an optional field takes a number meant for another.
- **The first false fire.** 7 `loan` messages take `rental` under the Haiku lane with units, where T1 had no wrong recipe. Keeping only unique units removes them.
- **The split shrank the lists.** The Haiku lane wrote 132 aliases against T1's 220, and both lanes moved plain unit words out of their aliases. So this round's aliases-only reading, 81.7 and 75.1 percent on R1, is no fair before, and T1's lists are.

## T1c: words fitted from example messages

Read 2026-11-03 with the frozen rule, unedited, at the design session's word, with no lanes. Development evidence on seen rows, so it claims nothing and can only choose a method. Method and scorer were committed before any fitted list was scored, at `7dbde07`, and `research/seam/t1c-frozen.txt` holds their digests. `research/seam/t1c-fit.mjs` is 89 lines of plain counting: a phrase within 3 words of a field's true number scores how often it sits there, minus how often it sits near other numbers in the same messages, and it survives only by beating 0 and its score on every other field. The top 8 are kept, trained on one writer's rows with nothing dropped, and read on the other's. Language-model writers only, two vendors, real traffic unread by the user's choice.

The bar was the off-diagonal worst voice at most 35 percent blocking on c1, silent no higher than authored. **It is missed: 49.5 and 56.7 percent, with silent 3 and 1 against authored's 16 and 15.**

| Nothing dropped, 9 recipes held: blocking, silent, wrong in `subject` | Read on the Haiku writer | Read on the Grok writer |
| --- | --- | --- |
| c1, floor | 74.2%, 19, 41 | 66.0%, 19, 38 |
| c1, authored | 51.5%, 16, 37 | 54.6%, 15, 40 |
| c1, T1's blind aliases, other lane | 38.1%, 16, 38 | 48.5%, 15, 39 |
| c1, fitted on the other writer | 49.5%, 3, 7 | 56.7%, 1, 2 |
| c1, fitted, no word of any description or the task | 74.2%, 19, 41 | 72.2%, 19, 38 |
| R1, authored | 2.0%, 5, 31 | 6.6%, 7, 28 |
| R1, T1's blind aliases, other lane | 20.8%, 6, 15 | 12.2%, 7, 28 |
| R1, fitted on the other writer | 30.5%, 13, 15 | 29.4%, 0, 3 |

- **The gain may all be the writers' brief.** Both writers saw the same field descriptions and task, and 76 of 92 and 76 of 96 words kept on c1 hold a word from them. Without those words the lists read no better than the floor. That removal overcorrects, since a person may use those words too, so the truth sits between the two fitted rows and this corpus cannot say where.
- **Fitting does reach what blind lists missed.** Silent falls to 3 and 1, and wrong in `subject` to 7 and 2. Removing only the field's own description brings the 15 silent rows on one field back.
- **Collisions are the largest blocker on c1.** 29 and 27 messages hold a `conflict`, against 7 and 2 for T1's lists. One word sits beside one field in one writer's text and beside another field in the other's, so the rule behaviour the design session named matters once a list holds that word.
- **More examples do not help.** Read on cases not trained on, with six c1 cells per size: 5 messages a recipe read 42.7 to 64.6 percent, 10 read 47.8 to 62.7, and 20 read 45.9 to 62.2, against 49.5 and 56.7 for all. The ceiling is the method and the collisions, not the sample.
- **Few examples carry a tail.** One of the six cells at 5 messages reads 19 silent, all wrong values: that collision gives one field another field's number with no question. At 10 and 20 silent reads 0 to 2.
- **R1 is worse than both references,** and `loan` reads 100 percent blocking in every cell, even on the rows it trained on. Its `term` list is empty under one writer and misses under the other, and the rest of that is not traced.
- **The window is not leaking.** A window of 5 reads as 3 does, at 49.5 and 57.7 percent. Touching the number only reads 57.7 and 27.8, so words farther off add noise in one direction.
- **T0 was more generous than this method.** T0 added its words to the authored aliases. Its words alone read 41.2 and 37.1 percent, which still beats this method, and its authored aliases are worth about 26 points in one direction. This method with authored aliases kept reads 39.2 and 30.9.
- **No false fire at full training:** 0 wrong recipes in every cell. One draw at 5 messages reads 2 on R1.

Post hoc and no claim, chosen after seeing these rows, in `research/seam/t1c-why.txt`: touching the number only, with two words off the stop list, reads 38.1 and 20.6 percent on c1, silent 4 and 0, and 24.4 and 11.2 percent on R1. Keeping authored aliases as well reads 38.1 and 14.4 on c1. It still misses the bar, and it has not faced the brief's words being removed.

## What a missing field does at a gate

Read 2026-11-03 through the source of `reason`, `qualifier`, and `program`, then run end to end against the checkouts' builds, with two live controls per operator so that no pass is a dead rule: `research/seam/seam2.mjs` and `research/seam/seam2.txt`. Every operator read as the source predicted. Take a restriction ruling on the rule `licensed equals false`, and a subject with no `licensed`.

1. `Evaluator.evaluate` resolves `undefined`, compares with `===`, and returns `met: false` with no `error`.
2. `LogicalReasoner` reads only `.met`, so the rule has `applied: false`. Its `errors` hold only malformed rules, so `success` is `true`.
3. `rulingToFinding` copies `applied: false`. `deriveFindingEligibility` keeps only applied findings, and `combineEligibilities` returns `eligible` for an empty list.
4. `Program` sees an eligible, successful qualification, goes on to rate, and with an authority returns `approved`, with `validate` reporting nothing.

| On a missing field | Operators | A restriction written with it |
| --- | --- | --- |
| Does not fire | `equals`, `above`, `below`, `from`, `to`, `any`, `between` | passes silently |
| Fires | `not`, `none`, `outside` | refuses |

So a missing field reads as whatever the rule's author happened to write, and every threshold on `above`, `below`, `from`, or `to` passes: `credit below 600` with no `credit` returns `approved`. `null` takes the same path, and so does a number written as a string. The only trace is `actual: undefined` on a premise, and nothing reads it: `checkToPremise` always sets `met` to a boolean, so the absent state `Premise` documents is not reached from a rule.

`reason`'s tests pin this for `equals`, `not`, `any`, and `none`, so it is the published contract and not an accident.

Factors differ, and they fail both ways. A `required` factor reports an error: on a rated line the status is `unrated` with no decision, and in a derivation the qualifier fails closed to `referral`. A factor without `required` contributes 0 with `success: true`: a rated line returns `approved` with the amount short by that factor, and a derived score read by `below` returns `denied`.

## Whether a head compiles to a `QuantitativeDefinition`

Hand-set weights from exact integer arithmetic, not a fit. Same 4000 subjects on Node 26 and Chromium 156. Firefox and WebKit are unread.

| Shape, one factor a feature | JSON | `reason` call, Node and Chromium | Direct loop | Host difference | `reason` against direct |
| --- | --- | --- | --- | --- | --- |
| 16 features by 8 bins | 8640 B | 18.9, 19.1 µs | 0.9, 0.8 µs | 0 of 4000 | 0 of 4000 |
| 32 by 16 | 30553 B | 35.6, 38.1 µs | 3.4, 2.3 µs | 0 of 4000 | 0 of 4000 |
| 200 by 8 | 106865 B | 228.6, 207.8 µs | 19.3, 19.8 µs | 0 of 4000 | 0 of 4000 |

- These compare `groups[0].value`. `result.value` differs from it on all 4000, because `QuantitativeReasoner` rounds to `DEFAULT_PRECISION`, 4 decimals, when a definition sets none.
- With `required: true` on every factor and no `fallback`, a missing field, an unknown category, a value past the last bin, a gap between bins, `null`, `NaN`, and a boolean all read `success: false`. Without `required`, a missing field and an unknown category read `success: true` with that factor contributing 0.
- `'1.5'`, `'0x2'`, and `'2e0'` coerce silently, so a feature has to reach the engine as a number.
- `Math.pow(10, 23)` reads `1.0000000000000001e+23` on both hosts, so rounding is not a safe path to exactness.
