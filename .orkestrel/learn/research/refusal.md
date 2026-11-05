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

## After rows 7, 8, and 9

Read on `interpret` `f999cbb`, by the same scorer, and read again by a session that did not write the rows, which matched on every row. Development-set figures again, because the rows were built while reading these corpora.

| Corpus, writer | Right | Asked | Silent | Latent |
| --- | --- | --- | --- | --- |
| r1 grok | 9 | 231 | 0 | 32 |
| r1 haiku | 4 | 236 | 0 | 4 |
| c1 grok | 6 | 114 | 0 | 0 |
| c1 haiku | 9 | 111 | 0 | 1 |
| c2 grok | 4 | 116 | 0 | 1 |
| c2 haiku | 2 | 118 | 0 | 14 |
| c3 grok | 0 | 120 | 0 | 16 |
| c3 haiku | 0 | 120 | 0 | 3 |
| All 1,200 | 34 | 1,166 | 0 | 71 |

The rows cost 16 right cases for 24 fewer latent ones, each scored as its own column:

| Column | Right | Asked | Latent |
| --- | --- | --- | --- |
| Before the rows | 50 | 1,150 | 95 |
| An article links only a number after the anchor | 40 | 1,160 | 81 |
| Adding a preference for an adjacent number, dropped | 37 | 1,163 | 84 |
| A broad gate on the reader's suspect and changed marks, dropped | 31 | 1,169 | 56 |
| A gate needing an explicit correction in the text, kept | 40 | 1,160 | 72 |
| A fuzzy alias claims nothing, kept | 34 | 1,166 | 71 |

The broad gate removed 16 more latent cases, and it asked on 49 facts that were correct, six of them with no correction in the truth, so the ruling narrowed it. The adjacency preference scored worse than the article rule alone.

## After rows 13 to 17

Read on `interpret` `6ce157a`, and again on `196a8d9`, which took `and` and `with` as links where an anchor or a number follows. Every corpus row stands at the next section's table: 35 right, 1,165 asked, 0 silent, and 68 latent of 1,200, holding 63 wrong fields.

**The corpora could not see these rows.** They close none of the 68 latent cases, because the corpora hold few of these forms. What proves them is the reviewer's own messages, each now asking with no partial value held, and the standing table of whole numeric forms. A clean column here says nothing about whether a row was needed.

**What each cost, in correct facts newly asked.**

| Row | Asked on correct facts | Wrong fields removed | Right cases moved |
| --- | --- | --- | --- |
| A number followed by a word neither anchor nor link, in its general form | 25 | 3, all in the reviewer's messages | 0 |
| The same in its narrow form, taken out | 277 | 8, of which 5 in the corpora | 3 lost |
| A tied anchor contests both its numbers | 1 | the reviewer's one | 0 |
| `and` and `with` taken as links whatever follows them, replaced by the narrower form below | 3 fewer | 0 | 0 |
| The narrower form, which is what landed | those 3 return | 0 | 0 |

The general form missed the keep rule set before its run, at 8.33 against 5, and the design session overrode the rule on the record. M3 reads it with everything else, under `plan.md` O33. All three questions the broad links removed came back under the narrow form, more than the one the design session expected, each in a message already asking: `income is $134,000 and the upfront fee`, `fee is $3,200 and I make $55,000`, and `income is $190,000 and there's a $5,900 upfront fee`. So the narrow form is the same on the corpora as having no such links, and what it gains is on messages the corpora don't hold, such as `amount 50000 and income 120000`.

**What the links were allowed to let through.** Taken whatever followed them, `and` and `with` let `amount 50000 and up`, `and more`, `and change`, `amount 50000 with interest`, and `income 120000 and rising` claim the stated number with nothing left to ask about, and no corpus message has this form, so the column couldn't see it. The design session narrowed them: a link holds only when an anchor or a number follows, with one article allowed between. `and up` changes what the number means, so it gets one question, and a wrong amount never reaches the decision. `amount 50000 and 60000` and `years 3 and 6 months` still ask, on the number left unclaimed. This is the last change to this rule before M2's read. A known limit stays for M3: `amount 50000, and up` still claims 50000, because punctuation breaks the following-word test.

**The length.** `INTERPRET_TEXT_LIMIT`, 65,536 UTF-16 units, refuses at the first door, with no option to raise it. A counting probe found one loop behind the quadratic: an article check was handed nearly the whole preceding text for every number, 238 million characters at the limit, and now 1. A message at the limit reads in about 74 ms on this host, three reads under load.

## What isn't declared refuses

Read on `interpret` `cb0bb5c`, and read again by a session that did not write it, which matched on every row.

| Column | Right | Asked | Silent | Latent | Wrong fields held |
| --- | --- | --- | --- | --- | --- |
| `f5bf71e` | 35 | 1,165 | 0 | 68 | 63 |
| The two laws | 33 | 1,167 | 0 | 24 | 19 |

| Corpus, writer | Right | Asked | Silent | Latent | Wrong fields |
| --- | --- | --- | --- | --- | --- |
| r1 grok | 9 | 231 | 0 | 4 | 0 |
| r1 haiku | 5 | 235 | 0 | 2 | 1 |
| c1 grok | 6 | 114 | 0 | 0 | 0 |
| c1 haiku | 7 | 113 | 0 | 1 | 1 |
| c2 grok | 4 | 116 | 0 | 1 | 1 |
| c2 haiku | 2 | 118 | 0 | 0 | 0 |
| c3 grok | 0 | 120 | 0 | 13 | 13 |
| c3 haiku | 0 | 120 | 0 | 3 | 3 |

**The case for inverting.** M1's re-audit found `amount 3_000_000`, `3mn`, `30 00 000`, and `3 миллиона` each reading a part and approving past the authority's limit, and every review before it had found the next such form. The cause was one design error: the reader decided what was wrong by listing it, and kept the digit by default. So `plan.md` § Sequence holds two laws of what is admitted, and 20 groups of rules became 2.

**The largest error was one no review named.** 30 of the 44 wrong fields removed are one form: `$38.50 an hour` held `hours=38.5`, because `an` was an unconditional link. 14 more are `350W` held as `panels=350`. Neither was on any list, because the lists only ever held what someone had noticed. For the debrief's record under `plan.md` O32: when each review finds the next entry of a refusal list, invert it to what's admitted, and the column shows what the reviews never reached.

**What it cost.** Two right cases, both now on `known-limits.md`, and import and at-limit cost read flat, 48.32 ms to 47.14 ms and 335 ms to 325 ms. 19 wrong fields remain, 16 of them on c3's revised values, which `plan.md` D22 holds and M2's reader may catch. There was no keep rule, because this is the floor and not tuning.

**The seam's stop.** An independent read found Law 2 reading one side of a number, so `1 – 3 years` read 3 and approved. `interpret` `74afa82` reads both sides, moving no case: 33, 1,167, 0, and 24, confirmed by a second session on every row. Its six added checks are the one place net rules rose, against the two laws' 18 fewer, and every law now has a table on both sides. There is no further review on this reader. What it would find is on `known-limits.md` until M3 says it costs a decision.

**The clause that admitted what the law refuses.** The law's first form let a link followed by a number hold, so `amount 5 of 3000000` kept 5, and `amount 50000 and 60000` decided on the first number when every field was filled. Taking that clause out asked on one more correct field and moved no case.

## A refusal says why

Added in `interpret` `377f933`, under `plan.md` O33. Before it, `years 3 months` asked for `years`, and the number and the reason were gone by the question, because the compiler's output held only what it claimed. A question's fault said `missing` on all four traced messages.

| Message | What the record now says |
| --- | --- |
| `years 3 months` | `3` at 6 to 7, following word `months`, field `years` |
| `amount 3 000 000` | `3 000 000` at 7 to 16, unreadable as a digit grouping, field `amount` |
| `amount 50000 income 120000 years` | `50000` and `120000`, each an anchor tie at field `income` |
| `value 25, sorry, 30` | `25`, a correction, field `value`; `30`, no anchor claimed it, no field |

The closed reasons are `following-word`, `unreadable`, `anchor-tie`, `correction`, `negation`, `unanchored`, and `collection`. Each is recorded where the decision is made, so `25` refused and `30` never anchored stay different facts. What it can't say, because nothing computes it, is the field an unanchored number was meant for and what the writer meant. No decision moved: every per-case outcome and traced digest matches the last column.

The same commit makes the extraction stage's record hold the reader's numbers, so `3 000 000` stops showing as `[3,0,0]`, which was the opposite of letting someone see where the issue was.

**What it cost, read interleaved in one ticket, each sample a fresh process.** On a message of 30,000 numbers at the text limit, the extraction stage goes from 9.46 ms to 138.19 ms, because it now runs a second reader pass, and assignment with the record goes from 15.25 ms to 22.88 ms. On a one-line message, extraction goes from 0.006 ms to 0.041 ms, and assignment is unchanged at 0.061 ms. So the worst case rises about 65 percent end to end, nearly all of it the stage record's reader pass, and the text limit is what bounds it.

## After rows 10, 11, and 12

Read on `interpret` `f65b39e`, and read again by a session that did not write the rows, which matched on every row. These are the last reading changes on `interpret` before M3, each kept by a rule set before its run. Row 10, no carrying by default, moves no column, because the scorer builds a fresh instance per message.

| Column | Right | Asked | Latent | Keep rule, and how it read |
| --- | --- | --- | --- | --- |
| Rows 7, 8, and 9, and row 10 | 34 | 1,166 | 71 | |
| An alias of several words claims as an exact token sequence, kept | 35 | 1,165 | 71 | At most 1 latent value per 3 right gained. It gained one net and added none. |
| `wait` counts as a correction, kept | 34 | 1,166 | 68 | At most 3 correct facts asked per latent value removed. It removed 3 and asked on none. |
| Both | 35 | 1,165 | 68 | |

| Corpus, writer | Right | Asked | Silent | Latent |
| --- | --- | --- | --- | --- |
| r1 grok | 10 | 230 | 0 | 32 |
| r1 haiku | 6 | 234 | 0 | 4 |
| c1 grok | 6 | 114 | 0 | 0 |
| c1 haiku | 7 | 113 | 0 | 1 |
| c2 grok | 4 | 116 | 0 | 1 |
| c2 haiku | 2 | 118 | 0 | 14 |
| c3 grok | 0 | 120 | 0 | 13 |
| c3 haiku | 0 | 120 | 0 | 3 |
| All 1,200 | 35 | 1,165 | 0 | 68 |

**A count is no column.** 556 of the 1,200 messages contain a multi-word alias, and 46 of the 141 aliases are multi-word, which suggested that claiming them would move `right` a long way. It gained one net, three on r1 and two lost on c1 haiku, and it restores none of the individual cases row 9 cost. It stays, because an alias an author declares should claim, and it added no latent value. Do not quote the usage count as what the alias is worth.

**Latent is the number to watch without a reader.** A latent case holds a wrong field behind a question. Answering that question closes it, and the wrong field then reaches the decision, so 68 of 1,200, or 5.7 percent, is where the reader-free route starts against bar 2's 1 percent of wrong decisions accepted. A wrong field does not always change a decision, and these recipes only sum their fields, so this is no reading of bar 2. M3 reads that. `plan.md` D22 holds what stays in it by the design session's stop: "116 panels, and each panel is 440 watts" still claims `panels: 440`, and "17 panels … though we first planned 31 panels" holds 31.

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
