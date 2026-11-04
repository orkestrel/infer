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
