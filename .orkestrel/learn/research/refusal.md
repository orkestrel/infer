# What refusing by default did to `interpret`

**Correction, 2026-11-04.** The first readings in this file describe the corpus, and they do not bound the code. An independent read found that at `interpret` `5104318` one required mapping answered `value 50k` with `{value:50}` and `value is not 20` with `{value:20}`, with no question asked. The scorer could not see this: a case that builds no subject scores `asked` before any field is read, so a wrong value behind a question counts as asked. Silent 0 therefore never meant no wrong values. Quote silent only beside the latent count in § After the family read.

## After the family read

`family-audit-verdict.md` rows 1, 2, 3, 5, and 6 are in this column. Right / asked / silent are cases. Latent counts the asked cases that hold a wrong field beyond the question, which delivery would carry after the question is answered.

| Corpus, writer | Right | Asked | Silent | Latent | Wrong value | Wrong recipe |
| --- | --- | --- | --- | --- | --- | --- |
| r1 grok | 14 | 226 | 0 | 34 | 30 | 4 |
| r1 haiku | 14 | 226 | 0 | 17 | 16 | 1 |
| c1 grok | 6 | 114 | 0 | 0 | 0 | 0 |
| c1 haiku | 10 | 110 | 0 | 2 | 2 | 0 |
| c2 grok | 4 | 116 | 0 | 1 | 1 | 0 |
| c2 haiku | 2 | 118 | 0 | 14 | 14 | 0 |
| c3 grok | 0 | 120 | 0 | 22 | 22 | 0 |
| c3 haiku | 0 | 120 | 0 | 5 | 5 | 0 |
| All 1,200 | 50 | 1,150 | 0 | 95 | 90 | 5 |

Those 90 cases hold 91 wrong fields: 61 hold another field's value, 25 a superseded value, all on c3, 3 a value for a field the message did not state, and 2 a number no field holds. Three rows show the shape. "$225,000 over 25 years at 4.5% if I earn $125,000 a year" holds `term: 125000`, because `year` is an anchor and `a` is a link. "at age 6" holds `pages: 6`, through a fuzzy alias. "73 panels, sorry, 71" holds `73`. No case left a stated field out, because any unclaimed stated number already asks, so that count has not been exercised.

Row 1 alone moved the total from 72 right to 80, earning 8 on c2. Row 2 moved it to 50, the trade the design session ruled, because a silent wrong answer costs more than right lost. These are development-set figures, read after rows 3, 5, and 6, on the corpora the rules were built while reading.

## The first readings

Readings taken 2026-11-04 against `interpret` `5104318` and its ancestors. One scorer reads every column, so each column scores the same way. The scorer and its saved rows stay out of this repository with the corpus, under `plan.md` D16.

The corpora are R1 and the cells c1, c2, c3, 1,200 messages across two writers, Grok and Haiku. The recipes are the frozen ones, converted mechanically to a `shape` with plain `numberShape`, so no bounds and no descriptions. `today` is published 0.0.19 and reproduces the design session's 53.8, 70.8, 77.5, and 70.8.

## The result

Right / asked / silent, percent, and the subjects built:

| Corpus, writer | today | refusing | subjects built |
| --- | --- | --- | --- |
| r1 grok | 16.3 / 30.0 / 53.8 | 9.2 / 90.8 / 0.0 | 22 |
| r1 haiku | 21.7 / 7.5 / 70.8 | 10.4 / 89.6 / 0.0 | 25 |
| c1 grok | 11.7 / 10.8 / 77.5 | 6.7 / 93.3 / 0.0 | 8 |
| c1 haiku | 26.7 / 2.5 / 70.8 | 14.2 / 85.8 / 0.0 | 17 |
| c2 grok | 0.0 / 48.3 / 51.7 | 0.0 / 100.0 / 0.0 | 0 |
| c2 haiku | 0.0 / 46.7 / 53.3 | 0.0 / 100.0 / 0.0 | 0 |
| c3 grok | 3.3 / 1.7 / 95.0 | 0.0 / 100.0 / 0.0 | 0 |
| c3 haiku | 0.8 / 0.0 / 99.2 | 0.0 / 100.0 / 0.0 | 0 |

Across all 1,200: right 142 to 72, silent 836 to 0, wrong recipes 231 to 5.

**Do not quote silent 0.0 alone.** A reader that always asks scores the same. What it means here is 72 subjects built across 1,200 messages, all 72 right, and none on c2 or c3. `interpret` alone is close to useless, and the composed model has to earn right back. It was not safe: § After the family read holds what this column could not see.

## Each step on its own

Each column changes one thing, cumulatively.

| Step | right cases | silent | right recipe | wrong recipe |
| --- | --- | --- | --- | --- |
| `today` | 142 | 836 | 817 | 231 |
| The door, position still filling | 142 | 708 | 817 | 231 |
| No fill by position, a below-floor optional asks, an unclaimed number asks | 56 | 82 | 817 | 231 |
| An anchor claims only in its clause, with no number as close | 50 | 0 | 817 | 231 |
| A recipe asks on a tie or with no domain | 50 | 0 | 802 | 5 |
| A number's span stops taking the spaces after it, a bug in the clause step | 49 | 0 | 802 | 5 |
| A recipe needs its own domain named | 49 | 0 | 802 | 5 |
| A number goes to the anchor nearest it | 61 | 0 | 802 | 5 |
| A text naming two domains names neither | 61 | 0 | 802 | 5 |
| Foreign numbers set aside from the unclaimed ask | 72 | 0 | 802 | 5 |

The door alone keeps every right case and stops 128 silent ones, mostly on c2.

## Why right is so low

Read on the `removed` column:

1. Recipe choice loses cases before anchors matter: r1 grok has no recipe on 61 and the wrong one on 50 of 240.
2. On the right recipe, a third of the stated facts on r1 and c1 have no anchor at all, and on those recipes a message states several, so one unanchored required fact asks the whole case. On c2 the digit-only `extractNumbers` is the obvious suspect.

The ask on an unclaimed number, on the cases it alone blocked, stopped 75 that would have been silent and cost 49 that would have been right. r1 was nearly all cost, 30 right against 2 silent, and setting foreign numbers aside recovered part of that.

## The reader

`scanNumbers`, named `readNumbers` at the time, was taken from the `read` section of the design session's plain rule, R2 in `research/seam.md`. Over the 1,200 messages, its 5,014 numbers match the original on value, every flag, and span. It adds `unreadable: 'overflow'`, and it walks a malformed text one time where the original walked it again per number word and per counted period.

## Limits

- Language-model writers only, two vendors, and real traffic is unread by the owner's choice.
- Truth is agreement with the program, and both corpus recipes only sum their fields, so this proves nothing about any domain.
- The scorer counts a wrong unasked field as silent even when another question already blocks delivery. The split into wrong accepted and latent, which `designs/route.md` asks for, is not counted in these tables.
- Development-set evidence: these rules were built while reading these corpora.
- The `rule` column quoted in messages was saved output, not re-run.
