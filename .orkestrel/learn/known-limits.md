# Known limits of the reader

What `interpret` reads wrong or lets through, kept here rather than fixed, under the freeze in `plan.md` § Sequence (O33). Each row holds its example message, so a run can test it. M3 reads which of these cost decisions, and those come back with their numbers.

A row leaves this list when a fix lands after M3 shows it costs decisions, or when a later reader closes it. A new reading rule enters `interpret` before M3 only if it is a wrong decision reproduced through the whole model and it holds for a class of messages. The two laws in `plan.md` § Sequence closed most of this list's first rows in `interpret` `cb0bb5c`, each read through the whole model: `116 panels, and each panel is 440 watts`, `50000 a month`, `5 of 3000000`, `3 a million`, `3 at most`, `3 to start`, `3 of them`, `3 is wrong`, `3 (months)`, `3 - months`, `3 (million)`, `50000/month`, `3 / 12`, `3+`, `3 €`, and `3€`.

## A wrong value that holds

| Example message | What it does | Why it stays | Source |
| --- | --- | --- | --- |
| `17 panels … though we first planned 31 panels` | holds 31 | a later anchor, stopped by the design session as depth tuned against sum recipes | `plan.md` D22 |
| `amount 50000, and up` | claims 50000 | the comma stays admitted unless a number follows it, and this is pinned by one named test | `plan.md` D25 |
| `years 3, months` | claims 3 | the same comma | M1's re-audit |
| `amount 3%`, `amount 3 percent` | claims 3 | percent is a declared form, and a claim doesn't check its unit | M1's re-audit |
| `my 401k`, `403k` with no anchor declaring them | reads 401,000 and 403,000, where they read foreign before | `k` is a declared suffix and the plan shape went with the lists, because no list-free rule tells them apart. A declared anchor keeps its own digits | the two laws |

## A right answer that asks

| Example message | What it does | Why it stays | Source |
| --- | --- | --- | --- |
| `amount 50000 income 120000` | asks for both | `income` sits equally close to each number, so the tie rule refuses both | the design session, on the two laws |
| `The rent is $3,875 a month for 6 months` | asks for the rent | `a` is a link only before an anchor, and `month` is not this recipe's `months` | the two laws, a right case lost |
| `Pickup is on the 8th.` | asks an optional field | `8th` is undeclared where it was a foreign ordinal, so it raises a doubt | the two laws, a right case lost |
| `borrow $590,000 at 3.25%` | asks for the amount | `at` is a link only before an anchor | the two laws, in a case already asking |
| `income is $134,000 and the upfront fee` | asks for the income | `upfront` starts no anchor | the narrowed links, in a case already asking |
| `the 6-battery setup over the 1-battery option`, `$8-per-thousand-showings`, `73 solar panels—wait, 71—rated 300 watts` | refuses the whole token, so a reader's proposal from it fails `appears` and asks | the token law working, since nothing declares these forms | M2's checks |
