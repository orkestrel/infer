# A language-model reader beside `interpret`

The design session's readings of 2026-11-04, the evidence under `designs/route.md`. Each ran on `qwen3.5:2b` at temperature 0 and seed 0, unless a section says otherwise. The population is the 1,200 messages of r1, c1, c2, and c3 across two writers, unless a section says otherwise. Right, asked, and silent are percent per message. The design session holds the raw rows, and the corpus stays out of this repository under `plan.md` D16.

## With the true recipe given

A field fill reads at a median of 837 ms and a p95 of 952 ms, on about 200 prompt tokens. The plain rule was scored with the true recipe.

| Reader | Right | Asked | Silent |
| --- | --- | --- | --- |
| Blind plain rule | 30.7 | 58.0 | 11.3 |
| Model, field names only | 66.0 | 11.8 | 22.3 |
| Model, names, with `appears` and `unshared` | 61.9 | 27.0 | 11.1 |
| Model, blind descriptions | 57.5 | 21.3 | 21.3 |
| Model, blind descriptions, with `appears` and `unshared` | **54.8** | **37.3** | **7.9** |
| The same plus `typed` | **45.6** | **51.7** | **2.7** |
| Model, the corpus's own descriptions, with both checks | 68.6 | 26.2 | 5.3 |
| The same plus `typed` | 57.9 | 40.3 | 1.8 |

Quote the two bold rows. A blind description was written by a lane that saw only the recipe name and field names. The corpus's own descriptions are the words the writers were briefed with, so they flatter, and the gap from 68.6 to 54.8 is that flattery.

- `appears`: a proposed value must equal a number the exact reader read from the message.
- `unshared`: two fields holding one value need that value stated twice.
- `typed`: an optional field the model left empty asks when a number the model did not claim could be its value, by type and bounds. A stated optional left out was 70 of the 100 wrong fields after the first two checks on the blind run.

What stays silent is mostly a revised value: c3 reads 5.8 on both writers under `typed`, and no check here separates an old stated number from a later one.

## What failed

- **Linking.** Exact code reads the numbers and the model links each to a field or `none`: right 27.1, silent 37.7. The model confuses fields and almost never says `none`.
- **Prompt examples.** "50k is 50000" in the system prompt made the model multiply plain numbers by 1000 on 6 of 6 smoke rows. Say "copy", and give no example.
- **Schema `description`.** The structured-output `format` constrains the output and never shows the schema to the model, so a description must sit in the prompt to do anything.
- **Agreeing with the rule's ties.** Right 26.1, asked 72.6, silent 1.3 on the blind run, which costs too much for what it adds over `typed`.
- **Quoting evidence.** Dropped in both forms. Flat `<field>_quote` keys on c3's 360 messages across three writers, with `typed`, read 45 right, 297 asked, 2 accepted wrong, and 16 latent, against the plain prompt's 144, 198, 8, and 10. It removes 6 accepted wrong answers, costs 99 right ones, and latent errors rise.

## The whole route, with no recipe handed over

The model chooses the recipe first, from all nine plus `none`, in about 510 ms, then fills that recipe's fields under the checks, at about 1.3 s a message.

Choosing alone reads 1,017 right, 183 wrong, and 0 `none` of 1,200. It never says `none`, so a choice is never a refusal. A wrong recipe almost never survives the fill: of the 183, 1 built a subject under the value checks and 0 under `typed`, because a wrong recipe's required fields are not in the message and `appears` catches what the model invents. A wrong choice ends as a question about the wrong recipe, which is safe and a poor question.

| Whole route | Right | Asked | Silent |
| --- | --- | --- | --- |
| Model chooses, model fills, value checks | 46.3 | 47.5 | 6.2 |
| The same plus `typed` | 38.9 | 59.5 | 1.6 |

By corpus under `typed`, right ranges from 18.3 to 59.2 and silent from 0.0 to 5.8, with the worst on c3, the revised values. The plain rule given the true recipe reads 30.7, 58.0, and 11.3 on these messages. `interpret` alone read 4.1, 95.9, and 0.0, 49 subjects and all right, at the step of `research/refusal.md` where it built 49.

## Field names in the choice list

Listing each recipe's field names in the choice list, as `- solar: Solar installation (panels, watts, budget, batteries, sun)`, moves choosing alone from 1,017 right and 183 wrong to 1,155 right and 45 wrong of 1,200, at about 665 ms against 510 ms. It still never says `none`. Of the 45 wrong choices, 1 built a subject.

| Whole route | Right | Asked | Silent | Right, before | Asked, before | Silent, before |
| --- | --- | --- | --- | --- | --- | --- |
| Model chooses, model fills, value checks | 52.6 | 39.8 | 7.7 | 46.3 | 47.5 | 6.2 |
| The same plus `typed` | 44.2 | 53.2 | 2.7 | 38.9 | 59.5 | 1.6 |

Right and silent both rise, because more messages reach the fill. This is development-set evidence, with the same limits as every reading here. The recipe rule's figures in § The recipe rule predate this prompt.

Split on the saved rows, that silent column is two things: a wrong answer delivery accepts, and a latent error behind a question that blocks delivery. Each row sums to 1,200 messages.

| Whole route, field names listed | Right | Asked | Accepted wrong | Latent |
| --- | --- | --- | --- | --- |
| Value checks | 631 | 477 | 61 | 31 |
| The same plus `typed` | 530 | 638 | 11 | 21 |

Quote the accepted count as the wrong answers delivered, 0.9 percent under `typed`, with the latent count beside it, because a latent error can survive a clarification turn. This scorer counts a wrong unasked field even when a question blocks delivery, so it hides nothing behind a question. The scorer in `research/refusal.md` returned `asked` before reading field values, which is why that file carries its own latent count.

## A third vendor, unseen

A third vendor's writer wrote 600 messages across r1, c1, c2, and c3, and nothing was tuned on them. This is the whole route with field names listed, in percent per message beside the counts.

| Whole route, unseen writer | Right | Asked | Silent | Accepted wrong | Latent |
| --- | --- | --- | --- | --- | --- |
| Value checks | 48.7 | 45.2 | 6.2 | 23 | 14 |
| The same plus `typed` | 41.0 | 57.2 | 1.8 | 5 | 6 |

| Corpus, with `typed` | Right | Asked | Silent |
| --- | --- | --- | --- |
| c1 | 50.8 | 49.2 | 0.0 |
| c2 | 38.3 | 59.2 | 2.5 |
| c3 | 48.3 | 48.3 | 3.3 |
| r1 | 33.8 | 64.6 | 1.7 |

The accepted-wrong rate held, at 0.8 percent against 0.9 on the tuned corpora. Recipe choice reads 600 right, 0 wrong, and 0 `none`. Read that as this writer stating requests plainly, not as choice being solved.

An earlier read of 240 of its messages, c1 and c3, had `typed` at 47.9, 50.4, and 1.7 with 2 accepted, the value checks at 55.4, 37.1, and 7.5 with 16 accepted, and recipe choice at 220 right, 20 wrong, and 0 `none`.

## The larger reader

`qwen3.5:4b` read the same 600 messages with the same prompts, at one seed, once. The reader is the host's choice, so this is what a host buys with the larger model at 2.6 times the wait. Bar 2 stays judged on `qwen3.5:2b`, and M3 reads both, because it is the same reader function.

| Whole route, unseen writer | Right | Asked | Silent | Accepted wrong | Latent | Median |
| --- | --- | --- | --- | --- | --- | --- |
| `2b`, plus `typed` | 41.0 | 57.2 | 1.8 | 5 | 6 | about 1.3 s |
| `4b`, plus `typed` | 56.5 | 42.0 | 1.5 | 1 | 8 | 3,368 ms, with p95 at 3,621 ms |
| `4b`, value checks | 67.3 | 27.0 | 5.7 | 4 | not read | the same |

| Corpus, `4b` with `typed` | Right | Asked | Silent |
| --- | --- | --- | --- |
| c1 | 68.3 | 31.7 | 0.0 |
| c2 | 55.8 | 37.5 | 6.7, all latent |
| c3 | 80.8 | 19.2 | 0.0 |
| r1 | 38.8 | 60.8 | 0.4 |

Recipe choice reads 600 of 600. This is the last reader experiment before M3, by the design session's stop on tuning the reader.

## The recipe rule

`designs/route.md` § Build item 1 states the rule. Scored on the same saved rows, it makes 792 right choices, 408 questions, and 0 wrong, against 178 wrong when the reader fills `interpret`'s no-matches. Joined with `typed` fills, it reads 378 right subjects, 815 questions, and 7 wrong accepted. Refusing an unsupported request is unmeasured.

## The superseded-value check

`designs/route.md` § Build item 6 states the check. It moves 547 right, 621 questions, and 32 wrong to 547 right, 628 questions, and 25 wrong. It needs fresh validation before any quote as a result.

## What the checks rest on

Read on CPU on saved rows, with `interpret` `cb0bb5c`, answering `designs/route.md` § Open. The first column reproduced this file's figures exactly. Right, asked, silent, accepted wrong, and latent, on the unseen writer's 600 messages:

| `typed` | `2b` | `4b` |
| --- | --- | --- |
| As earlier readings ran it: the rule's reader, `assign`, and bounds | 246 / 343 / 11 / 5 / 6 | 339 / 252 / 9 / 1 / 8 |
| `scanNumbers` less what the proposal claimed, on shape bounds | 181 / 409 / 10 / 2 / 8 | 241 / 350 / 9 / 1 / 8 |
| The same less what the reader's flags set aside, keeping the rule's field kinds | 198 / 392 / 10 / 3 / 7 | 275 / 310 / 15 / 1 / 14 |
| The same with no field kinds, **which is what a shape can ship** | **190 / 400 / 10 / 3 / 7** | **258 / 327 / 15 / 1 / 14** |

The flags set aside are `foreign`, `reference`, `unit`, `yearish`, `phone`, `weak`, and `loose`. An optional field left empty then asks if any number left is unreadable, has no exact value, or falls within the shape's `min` and `max`.

**So the flags don't hold `typed`'s line without `assign`.** On `2b` the shipped form reads 31.7 percent right and 0.50 percent accepted wrong, which clears the error limit and misses bar 2's 40. It delivers fewer wrong answers than the earlier form, 3 against 5, for less coverage, and that's the side of the line the user chose. On `4b` it reads 43.0 percent and 0.17 percent, with latent up from 8 to 14. These measure extraction on sum recipes, and bar 2 is M3's to read on decisions.

**A shape's own bounds hold, and they matter little.** The same numbers written as a shape's `min` and `max` give identical questions on all 5,040 saved proposals, and removing bounds altogether leaves the unseen totals unchanged. The corpus recipes declare none, and three recipes would have none at all.

**What's missing, which is why it isn't lifted from `assign`:**

1. A number's unit against the field's. `unit` says a number has one, so `running three days a week` loses its question when days was the field, which is the six asked-to-latent moves on `4b`.
2. A number counting something else. `2 cats` and `2,710,000 showings` carry no flag and no neighbor refusal, so each raises a doubt on every empty optional. `assign`'s `head` and life-noun checks did this.
3. A field's kind. Money and percent are not in a `numberShape`. Taking them away costs 8 right on `2b` and 17 on `4b`.
4. The token law's cost on `appears`: `the 6-battery setup` and `$8-per-thousand-showings` refuse whole, so a proposal from them fails.

Using a `following-word` record to remove a number from the free set was tried and dropped. It changed five proposals, gained no right case, and turned `My income is $172,000 a year` from asked into accepted wrong. `plan.md` D24 holds items 1 and 3 as a declaration for M3's number and the user's word.

## What the model reads

Read on `learn` `ce8dca2`, then again after its review's fix round, replaying saved replies through the public calls, with no model. The published checks reproduce the shipped column above exactly, case by case. Right, asked, accepted wrong, and latent, on the unseen writer's 600 messages:

| | `2b` | `4b` |
| --- | --- | --- |
| Published checks | 190 / 400 / 3 / 7 | 258 / 327 / 1 / 14 |
| Whole model, after the review's fix round | **164 / 432 / 3 / 1** | **201 / 391 / 1 / 7** |
| Whole model before it, without the support check | 176 / 420 / 3 / 1 | 213 / 378 / 1 / 8 |
| Whole model without the superseded check | 191 / 403 / 3 / 3 | 238 / 353 / 1 / 8 |
| Whole model without disagreement | 179 / 416 / 3 / 2 | 216 / 375 / 1 / 8 |

An independent rescore from the same saved replies, with its own classification through the public calls, read the whole-model row and the followed count the same, and no case differed on either reader.

**Carrying latent through `answer`,** a person who answers only what's asked ends with wrong accepted at 4 of 600, 0.67 percent, on `2b`, and 8 of 600, 1.33 percent, on `4b`. This is the first time latent has reached a number, and it's how bar 2's error limit is judged at M3. **The larger reader reads over the safety bar:** 8 of 600 is 1.33 percent with latent followed, against bar 2's 1 percent, while the smaller reads 0.67. So an option built on `4b` can't read as safer, and it trades error for coverage: it reads more right, and past the error limit. The whole model never reaches 40 percent on either reader on these messages, so the larger reader is a weaker bar 2 option than earlier readings suggested. For the debrief's record under `plan.md` O32: a figure that leaves latent out overstates a route, so carry it through the path a person takes.

**The support check.** A reader may name a field for a number nothing anchored, and it may not overrule a doubt the law named. Without this, `amount 3 миллиона` with a reply of 3 read `decided approved` at 3 past the authority, because 3 appears in the message, and `3 mln`, `3 crore`, and `50000 a month` read the same. It moves 12 right to asked on each reader, and 1 latent on `4b`, and these corpora hold too few such forms to show what it prevents, so its proof is a named test per form. M3's marked set is where a column can see it. For the debrief's record under `plan.md` O32: a new path to a decision needs the old path's refusals read against it, because the same hole came back through a new door.

**The superseded check.** It moves 15 right and 2 latent to asked on `2b`, and 25 right and no wrong value on `4b`, because `suspect` and `changed` are broad: `sorry` and `hang on` mark both numbers in a sentence. It stays as ruled, since it asks on doubt, and it's the first row M3 reads if coverage comes in short.

These figures measure extraction on sum recipes, and each reader ran at one seed.

## How to read silent

The saved scorer counts a wrong unasked field as silent even when another question already blocks delivery. Under `typed`, its 32 residual cases on the true recipe split into 10 wrong accepted subjects and 22 latent errors that could survive a clarification turn.

## What `interpret` owes the checks

The checks need an exact number reader. On c2, shorthand and word forms, `appears` and `unshared` over the digit-only `extractNumbers` read 0.0, 93.3, and 6.7. Over the rule's reader they read 55.4, 36.7, and 7.9. On the other corpora the two read nearly equal. `scanNumbers` in `interpret`, named `readNumbers` at `5104318`, is that reader, and `research/refusal.md` § The reader records its match.

## Limits

Quote these with every figure here:

- Language-model writers only, and real traffic is unread by the owner's choice.
- Truth measures agreement with the program, and both corpus recipes only sum their fields, so these figures measure extraction, not decisions.
- Each reader at one seed, and the larger one read once, on one vendor's 600 messages.
- `typed` in the readings above § What the checks rest on uses the rule's `assign` for its leftovers, and the rule's authored bounds. That section reads it without them.
