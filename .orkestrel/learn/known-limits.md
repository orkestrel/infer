# Known limits of the reader

What `interpret` reads wrong or lets through, kept here rather than fixed, under the freeze in `plan.md` § Sequence (O33). Each row holds its example message, so a run can test it. M3 reads which of these cost decisions, and those come back with their numbers.

A row leaves this list when a fix lands after M3 shows it costs decisions, or when a later reader closes it. A new reading rule enters `interpret` before M3 only if it is a wrong decision reproduced through the whole model and it holds for a class of messages.

| Example message | What it does | Why it stays | Source |
| --- | --- | --- | --- |
| `116 panels, and each panel is 440 watts` | claims `panels: 440` | stopped by the design session, as depth tuned against sum recipes | `plan.md` D22 |
| `17 panels … though we first planned 31 panels` | holds 31 | the same stop | `plan.md` D22 |
| `amount 50000, and up` | claims 50000 | punctuation breaks the following-word test, which is pinned by one named test | `plan.md` D25 |
| `amount 50000 a month`, `amount 5 of 3000000`, `amount 3 a million` | claims 50000, 5, and 3 | `a` and `of` are unconditional links | M1's re-audit, reproduced on `interpret` `f5bf71e` |
| `years 3 at most`, `years 3 to start`, `years 3 of them`, `years 3 is wrong` | claims 3 | `at`, `to`, `of`, and `is` are unconditional links | the same |
| `years 3, months`, `years 3 (months)`, `years 3 - months`, `amount 3 (million)`, `amount 50000/month`, `years 3 / 12`, `years 3+` | claims the digit | punctuation breaks the following-word test, D25's cause | the same |
| `amount 3%`, `amount 3 percent`, `amount 3 €`, `amount 3€` | claims 3, where `€3` refuses | a unit in or after the token, which the reader reads and the claim doesn't check | the same |
| `amount 50000 income 120000` | asks for both, a right answer that asks | `income` sits equally close to each number, so the tie rule refuses both, and asking holds no wrong value | the design session, on the two laws |
