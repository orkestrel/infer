# Known limits of the reader

What `interpret` reads wrong or lets through, kept here rather than fixed, under the freeze in `plan.md` § Sequence (O33). Each row holds its example message, so a run can test it. M3 reads which of these cost decisions, and those come back with their numbers.

A row leaves this list when a fix lands after M3 shows it costs decisions, or when a later reader closes it. A new reading rule enters `interpret` before M3 only if it is a wrong decision reproduced through the whole model and it holds for a class of messages. The two laws in `plan.md` § Sequence closed most of this list's first rows in `interpret` `cb0bb5c`, each read through the whole model: `116 panels, and each panel is 440 watts`, `50000 a month`, `5 of 3000000`, `3 a million`, `3 at most`, `3 to start`, `3 of them`, `3 is wrong`, `3 (months)`, `3 - months`, `3 (million)`, `50000/month`, `3 / 12`, `3+`, `3 €`, and `3€`.

## A wrong value that holds

| Example message | What it does | Why it stays | Source |
| --- | --- | --- | --- |
| `17 panels … though we first planned 31 panels` | holds 31 | a later anchor, stopped by the design session as depth tuned against sum recipes | `plan.md` D22 |
| `amount 50000, and up` | claims 50000 | the comma stays admitted unless a number follows it, and this is pinned by one named test | `plan.md` D25 |
| `years 3, months` | claims 3 | the same comma | M1's re-audit |
| `amount 3%`, `amount 3 percent`, `amount $5%` | claims 3 or 5 | percent is a declared form, and a claim doesn't check its unit | M1's re-audit; the reader's falsify round |
| `years 3. months` | claims 3 | a sentence end is a boundary, the sibling of `years 3, months` | the reader's falsify round |
| `3 years ago`, `3 years old` | claims 3 | a word after the anchor is outside what the law reads | the reader's falsify round |
| `amount 50000ish` | claims 50000 | the hedge mark is read only for a number before its anchor; M3 reads this form on 0 of 1,800 main rows and 2 of 46 marked rows written to test it, wrong on both routes (`plan.md` O39) | the reader's falsify round |
| `can I book a table for 2ish` | with `table for` declared, holds 2 and decides | the same hedge limit, reached through an alias. It's 1 row of a held-out read | H2's held-out hand reading |
| `perfect! book one table for monday at noon please`, `Book 1 table for me` | with `table for` declared, holds 1 | a number before the phrase: the alias reads a number on either side, and the one before it counts the tables. The first is the 1 real wrong binding `table for` added on Taskmaster-1's development rows | Taskmaster-1's development hand reading |
| `amount 007` | claims 7 | the digits are a declared form | the reader's falsify round |
| `EUR 50000 amount`, `GBP 90000 amount` | claims the digits | a word before a number passes, so `for 3 years` still reads, and `amount EUR 50000` asks | the reader's falsify round |
| `two thousand three thousand`, `five hundred hundred` | reads 5000 and 50000 | the word-number grammar, and it's uncommon | the reader's falsify round |
| `Reserve the lab microscope for 97 total hours. A supervisor will be present for 16 hours` | holds `hours` 16 | the modifier breaks the link to 97, so the word binds one number, which is the single-number gap in `plan.md` D24 | the review of `interpret`'s repair |
| `hours 30. hours 50. days 2` | computes `hours`, with 30 and 50 unclaimed and no question | a field both mapped and computed is computed | the review of `interpret`'s repair |
| turn 1 `hours 40`, turn 2 a conflict that asks, turn 3 no answer | carries 40 at 0.7 with no question | a carried value outlives the conflict that followed it | the review of `interpret`'s repair |
| `pre-lab hours 97. hours 16` | holds `hours` 16 | a phrase that fails the token gate still owns the word, so `hours` binds one number | the review of `interpret`'s repair |
| `Can I add two guests to my booked table`, `three of the four guests are veggie`, `4 people and a kid`, `we need 4 tables that each seat 10 people` | holds `people` 2, 3, 4, or 10 | the number counts an add-on or part of the group, and the anchor can't tell. H1 reads this and the next row on 5 of 4,250 rows of `RESTAURANTS-8K` development, under the bar. On every row the floor binds on `people`, read blind by two readers with a third on their differences, it's 12 of 473 on Taskmaster-1, 8 of 642 on RESTAURANTS-8K, and 0 of 566 on MultiWOZ, so it depends on how people write. The annotation holds the same number on the ones it marks, so the score reads 0 | H1's hand reading; `designs/partofgroup.md` |
| `Can I book a table for 12? I don't mind having two tables of 6. Or one for 5 people and one for 7.` | decides approved on 5, where 12 is the party | a number and a smaller alternative: the field word binds the alternative. It's 1 of 4,212 truth-known rows on a held-out read, and the only real wrong decision reader-free made there. Declaring `table for` happens to fix it, because 12 and 5 then conflict and ask, which isn't the same as a law fixing it | H2's held-out hand reading |
| `for 5 people and I need to cancel it` | decides on 5 | the request isn't a booking. By the design session's ruling there's no refusal word: a developer declares the other request as its own recipe, which makes the message name two recipes and ask. The score counts these rows right when a person wouldn't, 49 on blind aliases, because the annotation gives the party size | H1's hand reading; `plan.md` O49 |
| `amount 50000 a year` where `years` has the alias `year` | claims 50000 | `a` followed by an anchor is admitted, as the law is written | the reader's falsify round |
| `my 401k`, `403k` with no anchor declaring them | reads 401,000 and 403,000, where they read foreign before | `k` is a declared suffix and the plan shape went with the lists, because no list-free rule tells them apart. A declared anchor keeps its own digits | the two laws |

## A right answer that asks

| Example message | What it does | Why it stays | Source |
| --- | --- | --- | --- |
| `profit and loss 5. loss 6`, with mappings `profit and loss` and `loss` | asks | `and` is a clause break, so a phrase holding one owns nothing | the review of `interpret`'s repair |
| `term 30 interest rate, rate 6`, with `term`, and `rate` with alias `interest rate` | asks | the displaced span links term's 30, the same family as `age 25 hours 40. hours 40` | the review of `interpret`'s repair |
| `man-hours 97. 38 hours` | asks | the anchor pattern admits a hyphen, so `hours` occurs with two numbers. It is safe, and it is listed so nobody reads it as a bug | the review of `interpret`'s repair |
| `We have export clearance`, `We have no export clearance` | asks, on both routes, with a boolean field or a 0/1 number | a yes/no fact in words has no number for the exact checks to find, and a yes/no reader isn't in M3. If this row is what costs bar 2, it goes to the user as an option with the numbers | the design session, on M3's grid |
| `amount 50000 income 120000` | asks for both | `income` sits equally close to each number, so the tie rule refuses both | the design session, on the two laws |
| `The rent is $3,875 a month for 6 months` | asks for the rent | `a` is a link only before an anchor, and `month` is not this recipe's `months` | the two laws, a right case lost |
| `Pickup is on the 8th.` | asks an optional field | `8th` is undeclared where it was a foreign ordinal, so it raises a doubt | the two laws, a right case lost |
| `31 parcels that add up to 1,902 kilograms` | asks for the weight | the reader marks `up to` hedged, and a hedged number before its anchor asks, in a case already asking | the seam's last turn |
| `amount 50000, income 120000, 3 years in business.` | asks for the income | a comma followed by a number asks, which is very common in a list | the reader's falsify round |
| `amount 50000 and income 120000 and 3 years` | asks for the income | a link followed by a number asks | the reader's falsify round |
| `amount:50000, income:120000, years:3`, and with `=` | asks for all three | a glued anchor is an undeclared token | the reader's falsify round |
| `years 3 thanks`, `3 please`, `3 :)` | asks for years | the neighbor law | the reader's falsify round |
| `loan (amount 50000, income 120000, years 3)` | asks for years | `3)` is undeclared | the reader's falsify round |
| `amount 50000 - income 120000 - years 3`, also with `—`, `/`, `|`, `&`, `+` | asks for amount and income | lone punctuation asks | the reader's falsify round |
| `amount **50000**`, `` amount `50000` `` | asks | markup attached to digits is undeclared | the reader's falsify round |
| `amount $50,000 (USD)` | asks | the neighbor law | the reader's falsify round |
| `years 3, Q3 start` | asks for years | `Q3` holds a digit, so a number follows the comma | the reader's falsify round |
| `$2.05 million` | asks, where `$2.06 million` reads | binary rounding in the exact-precision check, for about 34 in 990 such forms | the reader's falsify round |
| `borrow $590,000 at 3.25%` | asks for the amount | `at` is a link only before an anchor | the two laws, in a case already asking |
| `income is $134,000 and the upfront fee` | asks for the income | `upfront` starts no anchor | the narrowed links, in a case already asking |
| `the 6-battery setup over the 1-battery option`, `$8-per-thousand-showings`, `73 solar panels—wait, 71—rated 300 watts` | refuses the whole token, so a reader's proposal from it fails `appears` and asks | the token law working, since nothing declares these forms | M2's checks |

## A reader's value M3 read wrong

Each holds for no class on M3's reading, under the ruling in `plan.md` O38.

| Example message | What it does | Why it stays | Source |
| --- | --- | --- | --- |
| `A single paper traces its origin … I saved the draft 3 times` | the reader holds `records` 3, and it decides with no question | one row, and the number is stated | `plan.md` O38 |
| `The specimen is a 1 for danger out of 4` | the reader holds `hazard` 4, the scale's top | one row, and the number is stated | `plan.md` O38 |
| `Training finished on this laboratory microscope is 6 hours, and I want 69 hours` | the reader holds `training` 69, the booking's number | one row, beside the `hours` class `plan.md` O38 reopens | `plan.md` O38 |
| `museum: records amount not 1. 3. 4.` with a reply of `amount` 4 | the reader holds `amount` 4 past a doubt that also covers it | a number's refusal records one field, so the law in `plan.md` O39 can't read a doubt two field words share. A crafted form, which M3's main rows don't show causing harm | the law's re-audit |

## Crafted cost, not a limit on a reading

A recipe declaring a link word such as `to` as an anchor reads quadratic at 65 KB, which is the developer's own choice.

A message at the text limit built as `loan: amount ====… 1 1 1…` reads in about 2 s, against about 74 ms for a message of ordinary shape. It is quadratic in one gap test, and bounded by the limit. The design session ruled it advisory, because it isn't a realistic load.
